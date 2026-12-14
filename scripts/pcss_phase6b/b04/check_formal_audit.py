"""Synthetic Windows J2 contracts. In-memory records only, no training artifacts or file outputs."""
import io
import json
import sys
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from scripts.pcss_phase6b.dense.check_fairness import fixture, example, D, N, PIN
from scripts.pcss_phase6b.replay_s import ledger, strict_receipts as cpu
from . import adapter, formal_audit as audit


def fake_head(seed, head):
    r = fixture(seed, "pcss")
    s, p, done = r["start"], r["policy"], r["done"]
    cfg, bind, e0 = p["config"], s["bindings"], s["e0_checkpoint"]
    s["recipe"] = cfg["recipe"] = "A0"
    if head == "native":
        for item in (s, cfg, bind):
            del item["objective"]
        del s["end2end"], bind["architecture"]
        p["architecture"] = audit.HEADS[head]
        s["native_adamw_signature_sha256"] = N.ADAMW_NATIVE
        s["initial_native_state_sha256"] = N.NATIVE_42 if seed == 42 else D(seed)
        e0.update(criterion_state_sha256=D(N.gains(0)), policy_sha256=D(dict(arm="pcss", supcon=8, pcss=24,
                  proto_fp32=True, semantic_precision=s["semantic_precision"])))
    return s, p, done


def journal(seed, head):
    s, p, done = fake_head(seed, head)
    total, slots, active = cpu.COUNTS[seed]
    stream, refs, rows = [], [], []
    for i in range(1, 4201):
        row = example(i)
        # Match just the published scalar budget. No real masks, classes, groups or step identities.
        n = (slots//active + int(i <= slots % active)) if i <= active else 0
        k = n + int(i <= total-slots)
        cls = [k,0,0,0,0,0]
        row.update(active_rois=k, selected_rois=k, normal_images=n, n_bn_unchanged=True if n else None,
                   class_exposures=cls, selected_class_exposures=cls, eligible_class_exposures=cls,
                   loss_weights=dict(yolo=1.,supcon=8.,pcss=24.), supcon_loss=0., pcss_loss=0.,
                   amp_skips=0, adamw_calls=1, ema_updates=i, decoder_updates=min(i,active),
                   matching_sha256=D([seed,i,"match"]), roi_target_sha256=D([seed,i,"roi"]),
                   n_replay_sha256=D([seed,i,"N"]))
        if n:
            row["proto_cv2"]["cv2_calls"].append(dict(branch="N",conv_fp32=dict(
                finite=True,dtype="torch.float32",shape=[n])))
        if head == "native":
            row["criterion"] = N.gains((i-1)//21)
            for branch in ("o2m","o2o"):
                row["native_loss_parts"].update({branch+"_"+k:1. for k in (*N.p5.NATIVE_LOSS_NAMES,"loss")})
                row["native_loss_parts"][branch+"_weight"] = row["criterion"][branch]
        refs.append(dict(prior_matching_sha256=PIN, prior_n_sha256=PIN, **{key:row[key] for key in cpu.KEYS}))
        by_class = {str(j):k if j==0 else 0 for j in range(7)}
        aux = dict(matched_roi_count=k, valid_roi_count=k, foreground_roi_count=k, normal_images=n,
                   matching_sha256=D([seed,i,"match"]), roi_target_sha256=D([seed,i,"roi"]),
                   n_replay_sha256=D([seed,i,"N"]), true_pairs=[{"has_supervision":True}]*k,
                   active_exposure_by_class=by_class, frozen_exposure_by_class=by_class)
        rows.append(cpu.projection(dict(mode="strict", native=dict(step=i, augmented_tensors_sha256=D(i)),
                    matching_sha256=aux["matching_sha256"], trace_sha256=PIN, auxiliary_evidence=aux)))
        stream.append(json.dumps(row).encode()+b"\n")
    # Separate static gaps from the complete log projection.
    refs[1]["matching_sha256"] = refs[2]["roi_target_sha256"] = refs[3]["n_replay_sha256"] = None
    raw = b"".join(stream)
    p["config"].update(frozen_class_exposures=[total]+[0]*5, frozen_normal_slots=slots,
                       frozen_active_aux_steps=active)
    s["config_sha256"] = s["bindings"]["config_sha256"] = D(p["config"])
    p["native_sha256"] = D([row[1:3] for row in rows])
    s["bindings"]["approval_sha256"] = D(p)
    done.update(policy_sha256=D(p), actual_class_exposures=[total]+[0]*5, frozen_class_exposures=[total]+[0]*5,
                normal_slots=slots, active=active, seed=seed, arm="pcss", stage="formal", status="TRAIN_COMPLETE",
                steps_sha256=sha256(raw).hexdigest())
    return s, p, done, raw, refs, rows


def cpu_check(seed, policy, done, raw, rows):
    """Use the unmodified strict_receipts.check with mocked file sources and sink."""
    shard = dict(seed=seed, first=1, last=200, manifest=policy["manifest"], plan=policy["plan_sha"],
                 stage="A0_STRICT_CPU", keys=list(cpu.KEYS), code=PIN, guard={"blocked":0}, rows=rows)
    files = {"VERIFIED.json":json.dumps(shard).encode(), "steps.jsonl":raw,
             "RECOVERY.json":json.dumps(dict(status="PASS",receipt_sha256=PIN,done_sha256=PIN)).encode(),
             "DONE.json":json.dumps(done).encode(), "POLICY.json":json.dumps(policy).encode()}

    class Virtual:
        def __init__(self, name):
            self.name = name

        def resolve(self, **kw):
            return self

        def absolute(self):
            return self

        def read_bytes(self):
            return files[self.name]

        def open(self, mode):
            return io.BytesIO(self.read_bytes())

        def __truediv__(self, name):
            return Virtual(name)

    def batches(root, manifest, e):
        return [dict(native={"augmented_tensors_sha256":r[1]}, trace_sha256=r[2], b04={"slots":r[7]}, b04_sha256=PIN)
                for r in rows[e*21:e*21+21]]

    def selections(root, manifest, e):
        return [dict(step=r[0], source_manifest_sha256=policy["manifest"], b04_sha256=PIN,
                     classes=r[8][:5]+[0]+r[8][5:], selected=[None]*r[6]) for r in rows[e*21:e*21+21]]

    args = SimpleNamespace(root=None, plan=None, manifest=policy["manifest"], plan_sha=policy["plan_sha"],
                           shard=[("VERIFIED.json",PIN)], recovered=Virtual("root"), receipt_sha=PIN, out=None)
    def fake_sha(path):
        return sha256(raw).hexdigest() if getattr(path, "name", "") == "steps.jsonl" else PIN
    with patch.multiple(cpu, Path=Virtual, sha256=fake_sha, print=lambda *a:None, create=True), \
            patch.object(cpu, "write_json_exclusive") as sink, \
            patch.object(ledger, "read_manifest", return_value={"seed":seed,"recipe":"A0"}), \
            patch.object(ledger, "read_epoch", batches), patch.object(adapter, "read_plan_epoch", selections):
        cpu.check(args)
        return sink.call_args.args[1]


class SyntheticOnly(unittest.TestCase):
    def test_both_heads(self):
        original = (N.protocol, N.training, N.gains, N.collect)
        protocols = {}
        for seed in (42,142):
            prior = {}
            for head in ("native","dense"):
                with self.subTest(head=head,seed=seed):
                    s,p,d,raw,refs,rows = journal(seed,head)
                    proof = audit.audit_steps(head,s,p,d,raw,refs)
                    checked = cpu_check(seed,p,d,raw,rows)
                    self.assertEqual(proof["rows_sha256"],checked["rows_sha256"])
                    self.assertEqual(proof["logged_triplets_sha256"],D([[r[3],r[5],r[4]] for r in rows]))
                    self.assertEqual(proof["budget_steps_checked"],4200)
                    self.assertEqual(proof["head"],head)
                    self.assertEqual(protocols.setdefault(head,proof["protocol_sha256"]),proof["protocol_sha256"])
                    self.assertEqual((N.protocol,N.training,N.gains,N.collect),original)
                    if prior:
                        self.assertNotEqual(prior["protocol_sha256"],proof["protocol_sha256"])
                        self.assertEqual(prior["rows_sha256"],proof["rows_sha256"])
                    prior = proof
                    other = "native" if head=="dense" else "dense"
                    with self.assertRaises(ValueError):
                        audit.audit_steps(other,s,p,d,raw,refs)
                    first, tail = raw.split(b"\n",1)
                    row = json.loads(first)
                    wrong = (N.gains if head=="dense" else audit.dense_fairness.clock)(0)
                    for change in (dict(criterion=wrong),dict(native_loss_parts={}),dict(matching_sha256=D(-1))):
                        with self.assertRaises(ValueError):
                            audit.audit_steps(head,s,p,d,json.dumps(dict(row,**change)).encode()+b"\n"+tail,refs)
                        self.assertEqual((N.protocol,N.training,N.gains,N.collect),original)
                    if head == "dense":
                        # An ambiguous static position must still be checked by full CPU comparison.
                        rows[1][3] = D("perturbed")
                        with self.assertRaisesRegex(ValueError,"Mismatch at U2"):
                            cpu_check(seed,p,d,raw,rows)
        self.assertNotIn("torch",sys.modules)


if __name__ == "__main__":
    unittest.main()
