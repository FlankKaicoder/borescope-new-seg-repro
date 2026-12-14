"""Exact integer mask intersections for the CPU-only Windows verification pass."""
import numpy as np

from scripts.pcss_phase6b.engine import evaluation as val
from tools.exp18.common import require


def packed(row, name, count):
    shape, bits = row[name+"_mask_shape"], row[name+"_mask_bits"]
    require(shape.shape == (3,) and shape[0] == count and (shape[1:] > 0).all()
            and np.array_equal(shape[1:]*4, row["net_shape"]) and bits.dtype == np.uint8
            and bits.shape == ((int(np.prod(shape))+7)//8,), "Invalid encoded masks")
    pixels = int(shape[1])*int(shape[2])
    if pixels % 8:
        arr = val._unpack(row, name, count)
        return np.packbits(arr.reshape(count,pixels), axis=1, bitorder="little")
    return bits.reshape(count, pixels//8)


def intersections(row):
    g, p = len(row["target_cls"]), len(row["pred_cls"])
    gt, pred = packed(row,"gt",g), packed(row,"pred",p)
    require(gt.shape[1]==pred.shape[1], "Mask dimensions differ")
    # Rows are little-endian. Count whole bytes, with zero padding if necessary.
    def counts(a):
        return np.bitwise_count(a).sum(1,dtype=np.int64)
    ap = counts(pred)
    for mask,area in zip(gt,counts(gt),strict=True):
        both = counts(pred & mask)
        yield both, ap+area-both


def check(row):
    for i,(inter,union) in enumerate(intersections(row)):
        require(np.allclose(inter / np.maximum(union,1),row["mask_iou"][i],atol=1e-6,rtol=0),
                "Packed mask IoU mismatch")
    gt, pred = row["gt_xyxy"], row["pred_xyxy"]
    for i,box in enumerate(gt):
        delta = np.minimum(box[2:], pred[:, 2:]) - np.maximum(box[:2], pred[:, :2])
        area = np.maximum(0, delta).prod(axis=1)
        union = (box[2:]-box[:2]).prod() + (pred[:, 2:]-pred[:, :2]).prod(axis=1) - area
        require(np.allclose(area / (union+1e-7), row["box_iou"][i], atol=2e-6, rtol=0),
                "Box IoU mismatch")
    for domain, field in (("box", "tp"), ("mask", "tp_m")):
        tp,_ = val.native.native_match_identities(row["pred_cls"], row["target_cls"],
                                                  row[domain+"_iou"], row["thresholds"].tolist())
        require(np.array_equal(tp, row[field]), "TP replay mismatch")
