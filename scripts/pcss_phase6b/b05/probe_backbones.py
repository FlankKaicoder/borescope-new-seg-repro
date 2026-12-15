"""B05 frozen feature providers. No remote downloads, no torch.hub, no optimizer."""
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PINS = {
    "nano": ("yolo26n-seg.pt", "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"),
    "small": ("yolo26s-seg.pt", "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"),
    "simsiam11": ("adapted_backbone_final.pt", "3ae6909d1d377ed18c8d532b7fde50cb0d64c092f4137dc035aff5a2a94f580c"),
    "dinov2": ("dinov2_vits14_pretrain.pth", "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
}
CHANNELS = {"nano": 128, "small": 256, "simsiam11": 128, "dinov2": 384}


def require(value, message):
    if not value:
        raise ValueError(message)


def verified(root, key):
    name, pin = PINS[key]
    path = Path(root) / name
    require(path == path.resolve(strict=True) and sha256(path.read_bytes()).hexdigest() == pin, "Input weight identity")
    return path


class DinoSpatial(nn.Module):
    """ViT-S/14 non-register, inference only. Accept exactly the original flat state dict."""
    def __init__(self, path):
        super().__init__()
        flat = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"cls_token": (1, 1, 384), "pos_embed": (1, 1370, 384), "mask_token": (1, 384),
                    "patch_embed.proj.weight": (384, 3, 14, 14), "patch_embed.proj.bias": (384,),
                    "norm.weight": (384,), "norm.bias": (384,)}
        for i in range(12):
            prefix = f"blocks.{i}."
            for part in ("norm1", "norm2"):
                for p in ("weight", "bias"):
                    expected[prefix + part + "." + p] = (384,)
            for part in ("ls1", "ls2"):
                expected[prefix + part + ".gamma"] = (384,)
            for name, shape in (("attn.qkv", (1152, 384)), ("attn.proj", (384, 384)),
                                ("mlp.fc1", (1536, 384)), ("mlp.fc2", (384, 1536))):
                expected[prefix + name + ".weight"] = shape
                expected[prefix + name + ".bias"] = shape[:1]
        require(set(flat) == set(expected), "Unexpected ViT-S/14 keys or registers")
        for name, shape in expected.items():
            value = flat[name]
            require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape and torch.isfinite(value).all(),
                    "Invalid teacher state")
            self.register_buffer(name.replace(".", "_"), value.detach().float(), persistent=False)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb, explicit_attention=False):
        require(rgb.shape[1:] == (3, 640, 640) and rgb.dtype == torch.float32, "Expected 640 RGB float")
        x = F.interpolate(rgb, size=(560, 560), mode="bilinear", align_corners=False, antialias=True)
        x = F.conv2d((x - self.mean) / self.std, self.patch_embed_proj_weight,
                     self.patch_embed_proj_bias, stride=14)
        x = x.flatten(2).transpose(1, 2)
        pe = self.pos_embed[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        # Official ViT-S/14 uses scale_factor, offset .1 and disabled PE antialiasing.
        pe = F.interpolate(pe, scale_factor=(40.1 / 37,) * 2, mode="bicubic",
                           align_corners=False, antialias=False, recompute_scale_factor=False)
        require(pe.shape[-2:] == (40, 40), "Teacher patch coordinate mismatch")
        pe = torch.cat((self.pos_embed[:, :1], pe.flatten(2).transpose(1, 2)), dim=1)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + pe
        for i in range(12):
            prefix = f"blocks_{i}_"

            def weight(name):
                return getattr(self, prefix + name)

            def linear(z, name):
                return F.linear(z, weight(name + "_weight"), weight(name + "_bias"))

            def norm(z, name):
                return F.layer_norm(z, (384,), weight(name + "_weight"), weight(name + "_bias"), 1e-6)

            qkv = linear(norm(x, "norm1"), "attn_qkv")
            q, k, v = qkv.reshape(len(x), 1601, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            if explicit_attention:
                attention = ((q * .125) @ k.transpose(-1, -2)).softmax(-1) @ v
            else:
                attention = F.scaled_dot_product_attention(q, k, v)
            merged = attention.transpose(1, 2).reshape(len(x), 1601, 384)
            x = x + weight("ls1_gamma") * linear(merged, "attn_proj")
            y = F.gelu(linear(norm(x, "norm2"), "mlp_fc1"))
            x = x + weight("ls2_gamma") * linear(y, "mlp_fc2")
        out = F.layer_norm(x, (384,), self.norm_weight, self.norm_bias, 1e-6)
        return out[:, 1:].transpose(1, 2).reshape(len(x), 384, 40, 40).contiguous()


def backbone(key, nano_dir, model_dir, device):
    path = verified(nano_dir if key == "nano" else model_dir, key)
    if key == "dinov2":
        model = DinoSpatial(path)
    else:
        from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
        if key == "simsiam11":
            weights = torch.load(path, map_location="cpu", weights_only=True)
            require(weights["scope"] == "EXP12.1_FORMAL_FINAL_BACKBONE"
                    and weights["encoder_layers"] == [0, 10] and weights["ssl_train_images"] == 668
                    and weights["epochs"] == 100 and not weights["val_images_seen"]
                    and not weights["test_accessed"] and not weights["test_images_seen"], "Legacy SSL scope")
            y = SegmentationModel("yolo11n-seg.yaml", ch=3, nc=80, verbose=False)
            encoder = nn.Sequential(*list(y.model.children())[:11])
            encoder.load_state_dict(weights["backbone"], strict=True)
            require(len(list(encoder.parameters())) == 120, "Legacy encoder changed")
        else:
            # Only the two SHA-pinned official Ultralytics archives allow native checkpoint loading.
            y, _ = load_checkpoint(str(path), device="cpu", fuse=False)
            require(type(y.model[-1]).__name__ == "Segment26" and y.model[-1].nc == 80, "COCO segmentation")
            encoder = y.model
        require(all(encoder[i].f == -1 and encoder[i].i == i for i in range(7)), "P4 backbone ancestry")
        model = nn.Sequential(*list(encoder.children())[:7])
        for i in (0, 1, 3, 5):
            conv = model[i].conv
            require((conv.kernel_size, conv.stride, conv.padding, conv.dilation)
                    == ((3, 3), (2, 2), (1, 1), (1, 1)), "Unexpected nominal sampling phase")
    model = model.float().to(device).eval().requires_grad_(False)
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
            "Feature extractor must be frozen")
    return model
