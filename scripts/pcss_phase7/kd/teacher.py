"""Frozen ViT-S/14 x_norm_patchtokens and physically aligned layer-16 P3 samples."""
import torch
from torch.nn import functional as F

from scripts.pcss_phase6b.b05 import probe as data, probe_backbones as nets
from scripts.pcss_phase6b.distill.prefix import tree_hash
from tools.exp18.common import require


BUFFER_SHA = "2885b915004a587a8361983e359db7811274d557beda84caf25a311160f70efb"
VALID = {560: 39, 1120: 78}
BATCH = {560: 4, 1120: 1}


def image_grid(size):
    """Coordinates are 640-canvas pixel edges. Keep equal physical extent."""
    require(size in VALID, "Unexpected teacher size")
    unit = 640/(size//14)
    centers = (torch.arange(VALID[size], dtype=torch.float32)+.5)*unit
    return centers, (centers-.5)/8


def valid_grid(source, size):
    rw, rh, x, y = data.letterbox(*source["source_size"])
    centers, j = image_grid(size)
    left, right = j.floor()*8+.5, j.ceil()*8+.5
    half = 640/(size//14)/2

    def axis(start, span):
        return ((centers-half >= start) & (centers+half <= start+span)
                & (left >= start+.5) & (right <= start+span-.5))

    return axis(y, rh)[:, None] & axis(x, rw)[None, :]


def align(student, size):
    """Evaluate bilinearly via strided slices, avoiding nondeterministic grid_sample backward."""
    require(student.ndim == 4 and student.shape[-2:] == (80, 80) and size in VALID, "Unexpected P3 shape")
    step = 2 if size == 560 else 1
    t = .9375 if size == 560 else .4375
    length = VALID[size]*step
    z = student[..., :length:step]*(1-t) + student[..., 1:length+1:step]*t
    return z[:, :, :length:step, :]*(1-t) + z[:, :, 1:length+1:step, :]*t


def geometry_test():
    axis = torch.arange(80, dtype=torch.float32)*8+.5
    ramp = torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None]
    for size in VALID:
        target, j = image_grid(size)
        expected = torch.stack(torch.meshgrid(target, target, indexing="ij"))[None]
        require(torch.equal(align(ramp, size), expected) and j.min() > 0 and j.max() < 79, "Physical P3 phase")


class Teacher(nets.DinoSpatial):
    """Retain the strict 175-key loader. Store no trainable parameters."""

    def __init__(self, path):
        super().__init__(path)
        require(len(dict(self.named_buffers())) == 177 and not list(self.parameters())
                and tree_hash(dict(self.named_buffers())) == BUFFER_SHA, "ViT-S/14 buffer identity")
        self.eval()

    def forward(self, rgb, size, *, explicit=False):
        require(size in VALID and rgb.dtype == torch.float32 and not self.training and
                rgb.shape[1:] in ((3, 640, 640), (3, size, size)) and not torch.is_grad_enabled(),
                "Frozen FP32 teacher input")
        n = size//14
        if rgb.shape[-1] != size:
            rgb = F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        x = F.conv2d((rgb-self.mean)/self.std, self.patch_embed_proj_weight,
                     self.patch_embed_proj_bias, stride=14).flatten(2).transpose(1, 2)
        pe = self.pos_embed[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, scale_factor=((n+.1)/37,)*2, mode="bicubic",
                           align_corners=False, antialias=False, recompute_scale_factor=False)
        require(pe.shape[-2:] == (n, n), "Unexpected position interpolation")
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)
        x = x + torch.cat((self.pos_embed[:, :1], pe.flatten(2).transpose(1, 2)), 1)
        for i in range(12):
            def w(name):
                return getattr(self, f"blocks_{i}_{name}")

            def linear(z, name):
                return F.linear(z, w(name+"_weight"), w(name+"_bias"))

            def norm(z, name):
                return F.layer_norm(z, (384,), w(name+"_weight"), w(name+"_bias"), 1e-6)

            qkv = linear(norm(x, "norm1"), "attn_qkv")
            q, k, v = qkv.reshape(len(x), n*n+1, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            if explicit:
                # Split queries only. Each softmax sees all keys and the class token.
                attended = torch.cat([((chunk*.125) @ k.transpose(-1, -2)).softmax(-1) @ v
                                      for chunk in q.split(256, dim=2)], dim=2)
            else:
                attended = F.scaled_dot_product_attention(q, k, v)
            heads = attended.transpose(1, 2).reshape(len(x), n*n+1, 384)
            x = x + w("ls1_gamma")*linear(heads, "attn_proj")
            hidden = F.gelu(linear(norm(x, "norm2"), "mlp_fc1"))
            x = x + w("ls2_gamma")*linear(hidden, "mlp_fc2")
        normalized = F.layer_norm(x, (384,), self.norm_weight, self.norm_bias, 1e-6)
        return normalized[:, 1:].transpose(1, 2).reshape(len(x), 384, n, n).contiguous()


def teacher(device):
    return Teacher(nets.verified(data.INPUTS, "dinov2")).to(device)


def compare(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == torch.float32 and
            torch.isfinite(a).all() and torch.isfinite(b).all(), "Teacher shape or finiteness")
    cosine = float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))
    error = float((a-b).abs().max())
    return dict(max_abs=error, cosine=cosine, passed=error <= .001 and cosine >= .99999)
