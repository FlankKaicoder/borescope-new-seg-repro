"""Same-graph A02 diagnostics with per-component VJPs and disposable AdamW clones."""
from contextlib import ExitStack
from copy import deepcopy
import math
from unittest.mock import patch

from tools.exp18.common import require

DOMAINS = {
    "backbone": tuple(f"model.{i}." for i in range(11)), "p3": ("model.16.",),
    "proto_cv2": ("model.23.proto.cv2.",), "o2m_cls": ("model.23.cv3.",),
    "o2o_cls": ("model.23.one2one_cv3.",),
}
SHARED = ("backbone", "p3", "proto_cv2")


def norm(x):
    if x is None:
        return None
    value = float(x.double().norm())
    require(math.isfinite(value), "Nonfinite component")
    return value


def cosine(a, b):
    if a is None or b is None:
        return None
    n, m = norm(a), norm(b)
    if not n or not m:
        return None
    return float((a.double()/n).dot(b.double()/m).clamp(-1., 1.))


def domains(torch, names, values, *, shared_only=False):
    out = {}
    for name, prefixes in DOMAINS.items():
        if shared_only and name not in SHARED:
            continue
        selected = [x for key, x in zip(names, values, strict=True) if key.startswith(prefixes)]
        require(selected, f"Empty VJP scope {name}")
        if not any(x is not None for x in selected):
            out[name] = None
        else:
            require(all(x is not None for x in selected), f"Disconnected subset of {name}")
            out[name] = torch.cat([x.reshape(-1) for x in selected])
    return out


def vjp(torch, params, value, scale, hooks):
    require(not hooks and value.ndim == 0 and value.requires_grad, "Loss disconnected")
    try:
        raw = torch.autograd.grad(value*scale, params, retain_graph=True, allow_unused=True)
        return tuple(g.detach().float().div_(scale) if g is not None else None for g in raw)
    finally:
        hooks.clear()


def adam(torch, adapter, named, grads, rate, ref):
    """Apply exactly one update to a new, independent optimizer on cloned leaves."""
    params = list(named.values())
    clone = {id(p): torch.nn.Parameter(p.detach().clone()) for p in params}
    groups = [dict(params=[clone[id(p)] for p in group["params"]]) for group in adapter.optimizer.param_groups]
    opt = torch.optim.AdamW(groups, lr=rate)
    opt.load_state_dict(deepcopy(adapter.optimizer.state_dict()))
    for group in opt.param_groups:
        group["lr"] = rate
    for p, g in zip(params, grads, strict=True):
        clone[id(p)].grad = None if g is None else g.clone()
    pre = float(torch.nn.utils.clip_grad_norm_(list(clone.values()), 10., error_if_nonfinite=True))
    post = float(torch.stack([p.grad.norm() for p in clone.values() if p.grad is not None]).norm())
    require(post <= 10.001, "Clip10 mismatch")
    opt.step()
    changes = domains(torch, named, [clone[id(p)].detach() - p.detach() for p in params])
    out = dict(preclip=pre, postclip=post, rate=rate, domains={})
    for name, delta in changes.items():
        native = ref[name]
        require(native is not None, f"No native gradient at {name}")
        d = -float(delta.double().dot(native.double()))
        require(math.isfinite(d), "Nonfinite AdamW projection")
        out["domains"][name] = dict(l2=norm(delta), descent=d, cosine_to_descent=cosine(-native, delta))
    return out, changes


def summarize(vec, weights):
    result = {}
    for name in DOMAINS:
        terms = {k:v[name] for k,v in vec.items()}
        if name in SHARED:
            require(terms["o2o"] is None and terms["o2m"] is not None, "Shared head route")
        if name == "o2o_cls":
            require(terms["o2o"] is not None and terms["o2m"] is None, "Single-head control")
        if name == "o2m_cls":
            require(terms["o2m"] is not None and terms["o2o"] is None, "Dense-head control")
        if name == "proto_cv2":
            require(terms.get("supcon") is None, "Unexpected SupCon -> Proto path")
        norms = {k:norm(v) for k,v in terms.items()}
        native = norms["native"]
        magnitudes = {k:(None if n is None else n*weights.get(k,1.)) for k,n in norms.items()}
        ratios = {k:(None if n is None or native is None or native <= 1e-12 else n/native)
                  for k,n in magnitudes.items() if k in weights}
        directions = {f"{a}/{b}":cosine(terms[a],terms[b]) for a,b in
                      (("native","supcon"),("native","pcss"),("supcon","pcss"),("native","joint"),
                       ("native","o2m"),("native","o2o")) if a in terms and b in terms}
        result[name] = dict(l2=norms, weighted_l2=magnitudes, weighted_over_native=ratios, cosine=directions)
    return result


def by_class(torch, named, model, parts, aux, weights, scale, hooks, native):
    """A single six-class stress batch. Keep the full active count in each contribution."""
    labels = aux["foreground_class"]
    require(set(labels.tolist()) == set(range(1,7)) and int(parts["valid_instances"]) == len(labels),
            "Expected six PCSS classes with complete support")
    coeff = torch.as_tensor(weights, device=labels.device, dtype=torch.float32)
    values = coeff[labels]*(parts["per_instance_ce"]+parts["per_instance_dice"])/len(labels)
    require(torch.allclose(values.sum(),parts["loss"],rtol=1e-5,atol=1e-6), "PCSS decomposition")
    out = {}
    for dec, cls in enumerate((0,1,2,3,4,6),1):
        term = values[labels==dec].sum()
        g = vjp(torch, tuple(named.values()), term, scale, hooks)
        shared = domains(torch, named, g, shared_only=True)
        out[str(cls)] = dict(count=int((labels==dec).sum()), component=float(term.detach()),
                             domains={k:dict(l2=norm(v), cosine_to_native=cosine(native[k],v))
                                      for k,v in shared.items()})
        del g, shared
    return out


def measure(adapter, cfg, packet, arm, *, rate, phase, use_classes=False):
    """No commits, no changes to live AdamW moments, gradients, scaler, EMA or BN."""
    import torch
    from tools.exp18.checkpoint import _restore_rng, _rng_for_safe_pickle
    from tools.pcss_phase5 import runtime as rt
    from scripts.pcss_phase6b.engine.worker import snapshot
    model = adapter.model
    step = packet["source_step"]
    clock = model.criterion.updates
    initial = snapshot(adapter,clock)
    saved = [(v,v.detach().clone()) for v in model.buffers()]
    rng = _rng_for_safe_pickle(native=True)
    precision = adapter.precision
    original = precision.evidence
    require(all(p.grad is None for p in model.parameters()) and model.training, "Unclean input")
    try:
        raw = dict(packet, evidence=dict(packet["evidence"]))
        if arm != "pcss":
            raw["auxiliary"] = None
            for key in ("matching_sha256","target_bytes_sha256","normal_replay_sha256"):
                raw["evidence"][key] = None
        if arm == "j0":
            raw["regions"] = None
        counts = packet["selected_class_exposures"] if arm == "pcss" else [0]*6
        torch.cuda.reset_peak_memory_stats()
        batch,regions,aux,identity,classes,active,normal_count = rt._batch(
            torch,raw,arm,counts,packet["replay_evidence"]["native"]["images"])
        require(active == (arm=="pcss"), "Missing paired supervision")
        branches = {}

        def observe(name, method):
            def capture(*args,**kwargs):
                output = method(*args,**kwargs)
                require(name not in branches, "Repeated native branch")
                branches[name] = output[0].sum()
                return output
            return capture

        with ExitStack() as ctx:
            ctx.enter_context(precision)
            ctx.enter_context(rt._autograd_context(True))
            criterion = model.criterion
            for name,part in (("o2m",criterion.one2many),("o2o",criterion.one2one)):
                ctx.enter_context(patch.object(part,"loss",observe(name,part.loss)))
            precision.begin_step(step)
            result, pc, total, w = rt._forward(torch,adapter,batch,regions,aux,arm,cfg,active,classes)
            precision.forward_receipt(expect_normal=active)
            require(set(branches)=={"o2m","o2o"}, "Missing native component")
            losses = dict(**branches, native=result["yolo"], joint=total)
            require(torch.allclose(criterion.o2m*branches["o2m"]+criterion.o2o*branches["o2o"],
                                   losses["native"],rtol=1e-5,atol=1e-5), "Native weighting")
            if arm != "j0":
                losses["supcon"] = result["supcon"]
            if active:
                losses["pcss"] = pc["loss"]
                losses["native_supcon"] = result["main"]
            weights = dict(o2m=criterion.o2m,o2o=criterion.o2o,supcon=w["supcon"],pcss=w["pcss"])
            named = dict(model.named_parameters())
            hooks = precision.evidence["a_backward"]
            scale = float(adapter.scaler.get_scale())
            vec, gradients = {}, {}
            for key, scalar in losses.items():
                g = vjp(torch, tuple(named.values()), scalar, scale, hooks)
                vec[key] = domains(torch,named,g)
                if key in ("native","native_supcon","joint"):
                    gradients[key] = g
                del g
            metrics = summarize(vec,weights)
            if arm != "j0":
                require(all(vec["supcon"][k] is not None for k in ("backbone","p3")), "SupCon route")
            if active:
                require(all(vec["pcss"][k] is not None for k in SHARED), "PCSS route")
            class_terms = by_class(torch,named,model,pc,aux,adapter.weights,scale,hooks,vec["native"]) if (
                active and use_classes) else {}
            values = {k:float(v.detach()) for k,v in losses.items()}
            # One ordinary joint reverse pass must reproduce the retained-graph VJP.
            (total*scale).backward()
            precision.backward_receipt(scale=scale)
            residual = []
            for p,g in zip(named.values(),gradients["joint"],strict=True):
                require((p.grad is None)==(g is None), "Joint gradient connection changed")
                if g is not None:
                    residual.append((p.grad.detach()/scale-g).abs().max())
            max_residual = float(torch.stack(residual).max())
            require(max_residual == 0., "Joint backward and scaled VJP are inconsistent")
            model.zero_grad(set_to_none=True)

        changes,updates = {},{}
        for key,g in gradients.items():
            updates[key],changes[key] = adam(torch,adapter,named,g,rate,vec["native"])
        ref = "native_supcon" if active else "native"
        contrasts = {}
        for name in SHARED:
            a,b = changes[ref][name],changes["joint"][name]
            first = updates[ref]["domains"][name]["descent"]
            second = updates["joint"]["domains"][name]["descent"]
            contrasts[name] = dict(reference=ref, cosine=cosine(a,b), difference_l2=norm(b-a),
                                   descent_loss=(first-second)/first if first>1e-12 else None)
        return dict(phase=phase, step=step, criterion=initial["criterion"], loss=values,
                    domains=metrics, weights=weights, classes=classes, class_terms=class_terms,
                    active=active, n_slots=normal_count, n_bn_unchanged=result["n_bn_unchanged"],
                    updates=updates, contrasts=contrasts, amp_scale=scale, vjp_residual=max_residual,
                    identity=identity, peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(), live_updates=0)
    finally:
        with torch.no_grad():
            for buffer, value in saved:
                buffer.copy_(value)
        model.zero_grad(set_to_none=True)
        adapter.precision.evidence = original
        _restore_rng(rng)
        require(snapshot(adapter,clock) == initial, "A02 modified a live training state")
