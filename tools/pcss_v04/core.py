"""Isolated PCSS v0.4 smoke routing and objective on native YOLO11n-seg.

This module has no training entry point, checkpoint handling, or dataset access.
Decoder width and ROI sampling conventions serve the smoke experiment only.
"""

from contextlib import ExitStack
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


FEATURE_CHANNELS = 64
NUM_CLASSES = 7  # Background, then the six PCSS defect classes.
IGNORE_INDEX = -100


def _batch_norm_modules(model):
    return {name: m for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)}


@torch.no_grad()
def bn_snapshot(model):
    """Clone the three tracked buffers of every native BN, including A-only layers."""
    snapshot = {}
    for name, module in _batch_norm_modules(model).items():
        for buffer in ('running_mean', 'running_var', 'num_batches_tracked'):
            value = getattr(module, buffer)
            if value is None:
                raise RuntimeError(f'{name} is missing required buffer {buffer}')
            snapshot[f'{name}.{buffer}'] = value.detach().clone()
    return snapshot


def bn_buffers_bitwise_equal(before, after):
    """Compare storage bytes to distinguish +0 and -0 and preserve NaN bit patterns."""
    return before.keys() == after.keys() and all(
        a.dtype == after[name].dtype
        and a.shape == after[name].shape
        and torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                        after[name].reshape(-1).contiguous().view(torch.uint8))
        for name, a in before.items()
    )


class YOLO11SegSmoke(nn.Module):
    """Run a native A training forward and a stop-gradient Proto.cv2 N prefix."""

    def __init__(self, model, save):
        super().__init__()
        self.model = model
        self.save = save
        from ultralytics.nn.modules import Segment

        head = model[-1]
        if not isinstance(head, Segment) or head.i != 23 or list(head.f) != [16, 19, 22] or head.npr != FEATURE_CHANNELS:
            raise ValueError('Expected the inspected native YOLO11n-seg / Proto architecture')
        self.p3_index = head.f[0]
        self._current_statistics = None

    @property
    def proto(self):
        return self.model[-1].proto

    def _replay_modules(self):
        # Derive the list from the modules reached by the pinned dependency route.
        prefix = tuple(f'model.{i}.' for i in range(self.p3_index + 1))
        proto_children = tuple(f'model.{self.model[-1].i}.proto.{name}.' for name in ('cv1', 'upsample', 'cv2'))
        return {
            name: module for name, module in _batch_norm_modules(self).items()
            if name.startswith(prefix + proto_children)
        }

    @staticmethod
    def _require_input(images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 640, 640) or len(images) == 0:
            raise ValueError('Smoke image input must be a nonempty [B,3,640,640] tensor')

    @staticmethod
    def _require_feature(feature, batch):
        if tuple(feature.shape) != (batch, FEATURE_CHANNELS, 160, 160):
            raise RuntimeError(f'Unexpected native Proto.cv2 shape: {tuple(feature.shape)}')

    def forward_a(self, images):
        from ultralytics.nn.tasks import BaseModel

        self._require_input(images)
        self._current_statistics = None
        if not self.training or not torch.is_grad_enabled():
            raise RuntimeError('The A smoke forward must run in train mode with gradients enabled')
        if any(not module.training or not module.track_running_stats for module in _batch_norm_modules(self).values()):
            raise RuntimeError('The A path requires native train BN with tracked buffers')

        modules = self._replay_modules()
        statistics, features = {}, []

        def capture(name):
            def hook(_module, arguments):
                if name in statistics:
                    raise RuntimeError(f'The pinned A graph called {name} more than once')
                incoming = arguments[0]
                with torch.no_grad(), torch.autocast(incoming.device.type, enabled=False):
                    variance, mean = torch.var_mean(incoming.detach().float(), dim=(0, 2, 3), correction=0)
                statistics[name] = (mean, variance)
            return hook

        with ExitStack() as stack:
            for name, module in modules.items():
                stack.callback(module.register_forward_pre_hook(capture(name)).remove)
            stack.callback(self.proto.cv2.register_forward_hook(lambda _m, _a, f: features.append(f)).remove)
            BaseModel._predict_once(self, images)
        if statistics.keys() != modules.keys() or len(features) != 1:
            raise RuntimeError('The actual native A route differed from the planned smoke route')
        feature = features[0]
        self._require_feature(feature, len(images))
        if not feature.requires_grad or feature.grad_fn is None:
            raise RuntimeError('The training A feature has lost its gradient graph')
        self._current_statistics = statistics
        return feature, statistics

    def _forward_to_p3(self, images):
        previous, output = images, []
        for layer in self.model[:self.p3_index + 1]:
            if layer.f != -1:
                previous = (output[layer.f] if isinstance(layer.f, int)
                            else [previous if index == -1 else output[index] for index in layer.f])
            previous = layer(previous)
            output.append(previous if layer.i in self.save else None)
        return previous

    @torch.no_grad()
    def forward_n(self, images, statistics):
        self._require_input(images)
        if not self.training or statistics is None or statistics is not self._current_statistics:
            raise RuntimeError('N requires statistics from the current A forward on this shared model')
        modules = self._replay_modules()
        if modules.keys() != statistics.keys():
            raise RuntimeError('Recorded A statistics differ from the N BN module set')
        before = bn_snapshot(self)
        visited = set()

        def replacement(name):
            def replay(module, incoming):
                if name in visited:
                    raise RuntimeError(f'The pinned N graph called {name} more than once')
                visited.add(name)
                mean, variance = statistics[name]
                if (mean.dtype != torch.float32 or variance.dtype != torch.float32 or mean.requires_grad
                        or variance.requires_grad or mean.shape != (incoming.shape[1],)
                        or variance.shape != mean.shape or mean.device != incoming.device or variance.device != mean.device):
                    raise RuntimeError(f'The supplied A statistics do not match {name}')
                with torch.autocast(incoming.device.type, enabled=False):
                    normalized = F.batch_norm(incoming.float(), mean, variance, module.weight, module.bias,
                                              training=False, momentum=0.0, eps=module.eps)
                return normalized.to(incoming.dtype)
            return replay

        try:
            with ExitStack() as stack:
                for name, module in modules.items():
                    stack.enter_context(patch.object(module, 'forward', MethodType(replacement(name), module)))
                p3 = self._forward_to_p3(images)
                feature = self.proto.cv2(self.proto.upsample(self.proto.cv1(p3)))
        finally:
            if not bn_buffers_bitwise_equal(before, bn_snapshot(self)):
                raise RuntimeError('N modified native BN buffers')
        if visited != set(modules):
            raise RuntimeError('N did not consume every expected BN statistic')
        self._require_feature(feature, len(images))
        if feature.requires_grad or feature.grad_fn is not None:
            raise RuntimeError('The N feature must be detached')
        return feature


def build_model():
    """Parse the installed architecture with random initialization and no dummy forward."""
    import ultralytics
    from ultralytics.nn.tasks import parse_model
    from ultralytics.utils import YAML

    cfg_path = Path(ultralytics.__file__).resolve().parent / 'cfg' / 'models' / '11' / 'yolo11-seg.yaml'
    cfg = YAML.load(cfg_path)
    cfg.update(scale='n', nc=NUM_CLASSES)
    model, save = parse_model(cfg, ch=3, verbose=False)
    return YOLO11SegSmoke(model, save)


class PCSSDecoder(nn.Sequential):
    """Use exactly the same decoder architecture in the PCSS and A-only cases."""

    def __init__(self):
        super().__init__(nn.Conv2d(FEATURE_CHANNELS, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, NUM_CLASSES, 1))


def decode_roi(decoder, feature_a, boxes, output_size, feature_n=None):
    """Decode aligned 16/28 candidate ROIs using input-image xyxy coordinates."""
    from torchvision.ops import roi_align

    if boxes.ndim != 2 or boxes.shape[1] != 5 or boxes.dtype != torch.float32 or boxes.device != feature_a.device:
        raise ValueError('boxes must be float32 [R,5] on the feature device, with pixel-space xyxy columns')
    if feature_n is not None and feature_n.shape != feature_a.shape:
        raise ValueError('A and N Proto.cv2 features must share the same shape')
    with torch.autocast(feature_a.device.type, enabled=False):
        feature = feature_a.float()
        if feature_n is not None:
            feature = feature - feature_n.detach().float()
        pooled = roi_align(feature, boxes, output_size, spatial_scale=.25, sampling_ratio=2, aligned=True)
    return decoder(pooled)


def weighted_instance_loss(logits, target, foreground_class, weights, pair_valid=None):
    """Return FP32 CE/Dice weighted once and divided by the number of valid paired ROIs.

    Background-only targets retain CE and contribute zero Dice. An all-ignore or
    absent pair drops out of the denominator. A zero-count batch has a connected
    zero objective, and can be backpropagated without any nonzero update.
    """
    if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES or target.shape != (len(logits), *logits.shape[2:]):
        raise ValueError('Expected logits [R,7,H,W] and target [R,H,W]')
    count = len(logits)
    if target.dtype != torch.long or foreground_class.shape != (count,) or foreground_class.dtype != torch.long:
        raise ValueError('Expected long semantic labels and one foreground class per ROI')
    if weights.shape != (count,):
        raise ValueError('Expected one global class weight per ROI')
    if pair_valid is None:
        pair_valid = torch.ones(count, device=logits.device, dtype=torch.bool)
    elif pair_valid.shape != (count,) or pair_valid.dtype != torch.bool:
        raise ValueError('pair_valid must be a Boolean vector over the ROIs')
    if any(t.device != logits.device for t in (target, foreground_class, weights, pair_valid)):
        raise ValueError('ROI objectives and masks must be on the logits device')

    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        valid_pixels = target.ne(IGNORE_INDEX) & pair_valid[:, None, None]
        valid_instances = valid_pixels.flatten(1).any(dim=1)
        num_valid = valid_instances.sum()
        if count == 0:
            zero = logits.sum() * 0.0
            empty = logits.new_empty(0)
            return dict(loss=zero, ce=zero, dice=zero, valid_instances=num_valid,
                        per_instance_ce=empty, per_instance_dice=empty, valid_instance_mask=valid_instances)

        legal_class = (foreground_class > 0) & (foreground_class < NUM_CLASSES)
        legal_weight = torch.isfinite(weights) & (weights > 0)
        if not bool((~valid_instances | (legal_class & legal_weight)).all()):
            raise ValueError('Each valid ROI needs a defect class in 1..6 and positive finite weight')
        class_index = torch.where(valid_instances, foreground_class, 1)
        per_pixel_target = torch.where(valid_pixels, target, IGNORE_INDEX)
        ce = F.cross_entropy(logits, per_pixel_target, ignore_index=IGNORE_INDEX, reduction='none')
        ce_per_instance = ce.sum(dim=(1, 2)) / valid_pixels.sum(dim=(1, 2)).clamp_min(1)

        index = class_index[:, None, None, None].expand(-1, 1, *target.shape[1:])
        prob = logits.softmax(dim=1).gather(1, index).squeeze(1)
        prob = torch.where(valid_pixels, prob, 0.0)
        foreground = target.eq(class_index[:, None, None]) & valid_pixels
        foreground_count = foreground.sum(dim=(1, 2))
        intersection = (prob * foreground).sum(dim=(1, 2))
        union_terms = prob.sum(dim=(1, 2)) + foreground_count
        dice = 1 - 2 * intersection / union_terms.clamp_min(torch.finfo(prob.dtype).eps)
        dice_per_instance = torch.where(foreground_count > 0, dice, 0.0)

        effective_weights = torch.where(valid_instances, weights.float(), 0.0)
        components = torch.stack((ce_per_instance, dice_per_instance), dim=1)
        ce_loss, dice_loss = (components * effective_weights[:, None]).sum(dim=0) / num_valid.clamp_min(1)
    return dict(loss=ce_loss + dice_loss, ce=ce_loss, dice=dice_loss, valid_instances=num_valid,
                per_instance_ce=ce_per_instance, per_instance_dice=dice_per_instance, valid_instance_mask=valid_instances)
