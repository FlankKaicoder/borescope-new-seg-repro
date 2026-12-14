"""Single predefined P2 variant, genuine dense-only construction and seven-class transfer."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv, Segment26
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
from ultralytics.utils.torch_utils import init_seeds

from tools.exp18.common import require, sha256
from tools.exp18.data import CLASSES
from tools.pcss_phase5 import model as prior

SMALL = "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"


class P2Segment(Segment26):
    """Extend only detection and coefficient heads. Keep Proto26 on levels 3 to 5."""

    def forward(self, x):
        low, *pyramid = x
        p2 = self.p2_fuse(self.p2_proj(low) + F.interpolate(pyramid[0], scale_factor=2, mode="nearest"))
        result = Detect.forward(self, [p2, *pyramid])
        preds = result[1] if isinstance(result, tuple) else result
        proto = self.proto(pyramid)
        if isinstance(preds, dict):
            if self.end2end:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = (tuple(t.detach() for t in proto) if isinstance(proto, tuple)
                                              else proto.detach())
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (result, proto) if self.export else ((result[0], proto), preds)


def extend(model):
    head = model.model[-1]
    prior._validate_topology(model)
    before = {k: v.clone() for k,v in head.state_dict().items()}
    head.__class__ = P2Segment
    head.p2_proj = Conv(64, 64, 1)
    head.p2_fuse = Conv(64, 64, 3)
    head.f = [2, 16, 19, 22]
    head.nl = 4
    model.save = sorted(set(model.save) | {2})
    head.stride = model.stride = torch.tensor([4.,8.,16.,32.])
    for name in ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3", "one2one_cv4"):
        blocks = getattr(head,name)
        blocks.insert(0,deepcopy(blocks[0]))
        if name.endswith("cv3"):
            with torch.no_grad():
                blocks[0][-1].bias.fill_(__import__("math").log(5/7/(640/4)**2))
    for key, value in before.items():
        name, rest = key.split(".",1)
        if name != "proto":
            idx, suffix = rest.split(".",1)
            key = f"{name}.{int(idx)+1}.{suffix}"
        require(torch.equal(head.state_dict()[key],value), "P3–P5 mapping drift")


def build(name, config, small):
    require(name in ("native","dense","small","p2"),"No combinations")
    init_seeds(42, deterministic=True)
    path = small if name == "small" else Path(config["coco_path"])
    require(path.resolve(strict=True)==path and sha256(path)==(SMALL if name=="small" else prior.COCO_SHA256),
            "Unrecognized COCO initialization")
    source,_ = load_checkpoint(str(path))
    require(len(source.names)==80,"COCO class count")
    yaml = deepcopy(source.yaml)
    if name=="dense":
        yaml["end2end"] = False
    graph = SegmentationModel(yaml,ch=3,nc=7,verbose=False)
    if name=="dense":
        require(not graph.end2end and not any("one2one" in k for k in graph.state_dict()),"True dense-only")
    graph.load(source, verbose=False)
    ref = source.state_dict()
    matched = {k for k,v in graph.state_dict().items() if k in ref and ref[k].shape==v.shape}
    require(all(torch.equal(v,ref[k]) for k,v in graph.state_dict().items() if k in matched), "Transfer")
    mapping = dict(compatible=len(matched), initialized=len(graph.state_dict())-len(matched),
                   missing=sorted(set(graph.state_dict())-matched))
    if name=="p2":
        extend(graph)
    graph.names = dict(enumerate(CLASSES))
    graph.task = "segment"
    return graph, mapping


def local_fp32(module, value):
    if torch.is_autocast_enabled("cuda"):
        with torch.autocast("cuda", enabled=False):
            out = type(module).forward(module, value.float())
        return out.to(torch.float16)
    return type(module).forward(module, value)


def training(graph, args, arm):
    head = graph.model[-1]
    c = head.cv2[1 if isinstance(head,P2Segment) else 0][0].conv.in_channels
    d = head.proto.cv2.conv.out_channels
    require(c==d and c in (64,128), "P3 or Proto26 channel mismatch")
    graph.args = deepcopy(args)
    graph._phase5_arm, graph._phase5_supcon = arm, 8
    if arm=="pcss":
        with torch.random.fork_rng(devices=[]):
            graph.region_projection = nn.Sequential(nn.Linear(c,128),nn.ReLU(),nn.Linear(128,128))
            torch.random.default_generator.manual_seed(42)
            graph.pcss_decoder = nn.Sequential(nn.Conv2d(d,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,7,1))
    graph.cuda().train()
    graph.criterion = graph.init_criterion()
    for layer in (head.proto.semseg[0], head.proto.cv2):
        layer.forward = MethodType(local_fp32,layer)
    return c
