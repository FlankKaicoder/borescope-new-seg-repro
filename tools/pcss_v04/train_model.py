"""PCSS auxiliary branches on a caller-owned native J1 training graph.

The caller supplies an initialized native model, the frozen TRAIN batch, ROI
targets, and the run authorization. This module does not own an optimizer,
checkpoint, data loader, execution budget, Lambda, or training loop.
"""

from contextlib import ExitStack

import torch

from tools.exp15 import regions as j1

from .core import (
    FEATURE_CHANNELS,
    IGNORE_INDEX,
    NUM_CLASSES,
    PCSSDecoder,
    YOLO11SegSmoke,
    decode_roi,
    weighted_instance_loss,
)


DECODER_PREFIX = 'pcss_decoder.'
ARMS = {
    'j1': (),
    'a_only': ('a_only',),
    'pcss': ('pcss',),
    'paired': ('a_only', 'pcss'),
}


def attach_pcss(model, *, decoder_seed):
    """Attach a decoder before optimizer and EMA creation, without advancing global RNG."""
    if not hasattr(model, 'region_projection'):
        raise ValueError('Attach the unchanged native J1 projection before the PCSS decoder')
    if hasattr(model, 'pcss_decoder'):
        raise ValueError('A PCSS decoder is already attached')
    if type(decoder_seed) is not int or decoder_seed < 0:
        raise ValueError('The caller must supply an explicit nonnegative decoder seed')
    reference = next(model.parameters())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(decoder_seed)
        decoder = PCSSDecoder()
    decoder.to(device=reference.device, dtype=reference.dtype).train(model.training)
    model.add_module('pcss_decoder', decoder)
    return decoder


def require_decoder_grad_state(model, *, active):
    """Check the post-backward contract for native AdamW and head-aware EMA."""
    decoder = getattr(model, 'pcss_decoder', None)
    gradients = [parameter.grad for parameter in decoder.parameters()] if decoder is not None else []
    if active:
        if not gradients or any(value is None for value in gradients):
            raise RuntimeError('An active PCSS decoder must receive its trainable gradients')
    elif any(value is not None for value in gradients):
        raise RuntimeError('An inactive PCSS decoder must retain grad=None')


class _SharedNativeRoute(YOLO11SegSmoke):
    """Reuse the smoke-verified numerical N route on the actual native modules."""

    def __init__(self, native_model):
        # This short-lived route shares the native model's actual modules. It is
        # never attached to the native model or included in an optimizer or EMA.
        super().__init__(native_model.model, native_model.save)
        if not native_model.training:
            raise RuntimeError('Current A batch statistics require a native model in train mode')
        self.training = native_model.training

    def capture(self, stack):
        modules = self._replay_modules()
        if any(not module.training or not module.track_running_stats for module in modules.values()):
            raise RuntimeError('PCSS requires TRAIN BN with running statistics on the replayed route')
        captured = {}

        def make_hook(name):
            def hook(_module, args):
                if name in captured:
                    raise RuntimeError(f'Unexpected repeated A BatchNorm call: {name}')
                incoming = args[0]
                with torch.no_grad(), torch.autocast(incoming.device.type, enabled=False):
                    var, mean = torch.var_mean(incoming.detach().float(), dim=(0, 2, 3), correction=0)
                captured[name] = (mean, var)
            return hook

        for name, module in modules.items():
            stack.callback(module.register_forward_pre_hook(make_hook(name)).remove)
        return captured

    def run_normal(self, image, statistics):
        # This object lives for one A/N graph only. The base route verifies
        # complete module consumption and all native BN buffers bit for bit.
        self._current_statistics = statistics
        return self.forward_n(image, statistics)


def _active_rows(auxiliary, device):
    if auxiliary is None:
        return None, None
    target = auxiliary['target'].to(device=device)
    if target.ndim != 3 or target.dtype != torch.long:
        raise ValueError('PCSS targets must be long [R,H,W] semantic maps')
    pair_valid = auxiliary.get('pair_valid')
    if pair_valid is None:
        pair_valid = torch.ones(len(target), device=device, dtype=torch.bool)
    elif pair_valid.dtype != torch.bool or pair_valid.shape != (len(target),):
        raise ValueError('pair_valid must be a Boolean vector with one entry per ROI')
    else:
        pair_valid = pair_valid.to(device=device)
    keep = pair_valid & target.ne(IGNORE_INDEX).flatten(1).any(dim=1)
    return target, keep


def _apply_decoder(decoder, feature_a, boxes_a, output_size, *, feature_n=None, boxes_n=None):
    if feature_n is None:
        return decode_roi(decoder, feature_a, boxes_a, output_size)
    from torchvision.ops import roi_align

    # A and N can be in different batch slots and can use different image counts.
    # The per-ROI xyxy geometry is identical. The same linear pooling on each
    # side gives the raw feature difference without duplicating full feature maps.
    if boxes_a.shape != boxes_n.shape or not torch.equal(boxes_a[:, 1:], boxes_n[:, 1:]):
        raise ValueError('Aligned A and N boxes must share the same input-pixel ROI geometry')
    with torch.autocast(feature_a.device.type, enabled=False):
        pooled_a = roi_align(feature_a.float(), boxes_a, output_size, spatial_scale=.25, sampling_ratio=2, aligned=True)
        pooled_n = roi_align(feature_n.detach().float(), boxes_n, output_size, spatial_scale=.25, sampling_ratio=2, aligned=True)
    return decoder(pooled_a - pooled_n)


def forward_train(model, batch, regions, *, arm, auxiliary=None, class_weights=None, output_size=None):
    """Return one native J1 forward and, optionally, one or both auxiliary objectives.

    ``batch['img']`` and ``auxiliary['normal_images']`` are normalized float
    tensors. ``boxes_a`` and ``boxes_n`` have [image_slot,x1,y1,x2,y2] rows.
    ``foreground_class`` is in 1..6. ``class_weights`` is indexed by these
    semantic ids, with its unused background entry equal to zero. An auxiliary
    batch with no nonignored, valid pair invokes neither Decoder nor N. Returned
    base and auxiliary losses are separate for independent component VJPs.
    """
    if arm not in ARMS or not model.training or not torch.is_grad_enabled():
        raise ValueError('Expected a supported PCSS arm and a grad-enabled TRAIN model')
    if not hasattr(model, 'region_projection'):
        raise ValueError('Native J1 region projection is missing')
    images = batch['img']
    if images.ndim != 4 or not images.is_floating_point():
        raise ValueError('J1 requires a normalized float TRAIN image batch')
    branches = ARMS[arm]
    device = images.device
    target, keep = _active_rows(auxiliary, device) if branches else (None, None)
    active = keep is not None and bool(keep.any())
    paired = active and 'pcss' in branches
    proto = model.model[-1].proto
    decoder = getattr(model, 'pcss_decoder', None)
    if active and decoder is None:
        raise ValueError('Active auxiliary forward requires a decoder attached before the optimizer')

    route = _SharedNativeRoute(model) if paired else None
    p3, cv2 = [], []
    with ExitStack() as stack:
        stack.callback(model.model[j1.P3_LAYER].register_forward_hook(lambda _m, _a, out: p3.append(out)).remove)
        if active:
            stack.callback(proto.cv2.register_forward_hook(lambda _m, _a, out: cv2.append(out)).remove)
        statistics = route.capture(stack) if route is not None else None
        yolo, native_parts = model(batch)

    if len(p3) != 1 or p3[0].shape[1] != FEATURE_CHANNELS or p3[0].grad_fn is None:
        raise RuntimeError('The native J1 forward must expose one differentiable raw64 fused P3')
    embedding = j1.project_regions(p3[0], batch['masks'], regions, model.region_projection)
    supcon = j1.supervised_contrast(embedding, regions.classes, regions)
    yolo = yolo.sum()
    main = yolo + 8.0 * supcon

    if not active:
        zero = main.new_zeros((), dtype=torch.float32)
        return dict(main=main, yolo=yolo, supcon=supcon, native_parts=native_parts,
                    auxiliary={key: dict(loss=zero, ce=zero, dice=zero, valid_instances=0) for key in branches},
                    feature_a=None, feature_n=None, a_statistics=None, decoder_active=False,
                    n_forward=False, n_bn_unchanged=None)

    if len(cv2) != 1 or tuple(cv2[0].shape[1:]) != (FEATURE_CHANNELS, 160, 160) or cv2[0].grad_fn is None:
        raise RuntimeError('PCSS expects one differentiable [B,64,160,160] Proto.cv2 A feature')
    if output_size is None:
        raise ValueError('The approved ROI output size must be supplied by the caller')
    if class_weights is None:
        raise ValueError('Active PCSS requires the approved global class weights')
    class_weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    if class_weights.shape != (NUM_CLASSES,) or float(class_weights[0]) != 0:
        raise ValueError('Expected seven global weights with zero in the unused background slot')
    labels = auxiliary['foreground_class'].to(device=device)[keep]
    if labels.dtype != torch.long or not bool(((labels > 0) & (labels < NUM_CLASSES)).all()):
        raise ValueError('An eligible ROI needs an explicit foreground class in 1..6')
    weights = class_weights[labels]
    boxes_a = auxiliary['boxes_a'].to(device=device, dtype=torch.float32)[keep]
    target = target[keep]
    feature_a = cv2[0]
    feature_n, boxes_n = None, None
    if paired:
        normal = auxiliary['normal_images'].to(device=device)
        if not normal.is_floating_point():
            raise ValueError('N must be normalized float before replay')
        boxes_n = auxiliary['boxes_n'].to(device=device, dtype=torch.float32)[keep]
        feature_n = route.run_normal(normal, statistics)

    losses = {}
    for key in branches:
        logits = _apply_decoder(decoder, feature_a, boxes_a, output_size,
                                feature_n=feature_n if key == 'pcss' else None, boxes_n=boxes_n)
        losses[key] = weighted_instance_loss(logits, target, labels, weights)

    return dict(main=main, yolo=yolo, supcon=supcon, native_parts=native_parts, auxiliary=losses,
                feature_a=feature_a, feature_n=feature_n, a_statistics=statistics,
                decoder_active=True, n_forward=paired, n_bn_unchanged=True if paired else None)
