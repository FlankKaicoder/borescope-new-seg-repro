"""Geometry probes on captured TRAIN polygons. No images are saved."""
import cv2
import numpy as np

from tools.exp18.common import require


def clip(points, bounds=(0., 0., 640., 640.)):
    """Sutherland-Hodgman on pixel-edge coordinates, returning the clipped vertex path."""
    a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for axis, bound, sign in ((0, bounds[0], 1), (1, bounds[1], 1), (0, bounds[2], -1), (1, bounds[3], -1)):
        good = (a[:, axis] - bound) * sign >= 0
        if not good.any():
            return np.empty((0, 2))
        if good.all():
            continue
        prev = np.roll(a, 1, axis=0)
        crossing = good != np.roll(good, 1)
        b, c = prev[crossing], a[crossing]
        weight = (bound - b[:, axis]) / (c - b)[:, axis]
        seq = np.empty((len(a), 2, 2))
        seq[crossing, 0] = b + weight[:, None] * (c - b)
        seq[:, 1] = a
        a = seq[np.column_stack((crossing, good))]
    return a


def area(points):
    if len(points) < 3:
        return 0.
    x, y = np.asarray(points, dtype=float).T
    return abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1))) * .5


def visibility(poly):
    full = area(poly)
    remain = clip(poly)
    visible = area(remain)
    ratio = visible / full if full > 1e-9 else None
    side = float(np.min(np.ptp(remain, axis=0))) if len(remain) else 0.
    return dict(full_px=full, visible_px=visible, visibility=ratio, short_edge=side)


def pooled(binary):
    """Return area, nonzero stride-8 cells, effective cells 1/sum(w^2), peak normalized weight."""
    step = binary.shape[0] // 80
    require(binary.shape == (step * 80, step * 80) and step in (2, 4), "Raster grid")
    weight = binary.reshape(80, step, 80, step).sum((1, 3), dtype=np.float64)
    mass = float(weight.sum())
    if not mass:
        return (0, 0, 0., 0.)
    return (int(mass), int(np.count_nonzero(weight)), mass ** 2 / float(np.square(weight).sum()),
            float(weight.max()) / mass)


def contrast(mask, labels, rgb, permitted):
    """Colour and texture proxies on stride-4 foreground and a two-pixel GT-free surrounding ring."""
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (labels == 0) & permitted
    target = mask & permitted
    if min(int(ring.sum()), int(target.sum())) < 4:
        return (None,) * 3
    a, b = rgb[target].astype(float), rgb[ring].astype(float)
    difference = float(np.linalg.norm(a.mean(0) - b.mean(0)))
    texture = float((a @ np.array([.299, .587, .114])).std())
    saturated = float(np.mean(a.max(1) == 255))
    return difference, texture, saturated


def masks(trace, image, transform):
    """Audit ratios from exactly the native pre-Format segments and rebind by unsorted identity."""
    from ultralytics.data.augment import polygons2masks_overlap
    if not trace.native_target_rows:
        return {}
    seg = trace.b02_preformat
    labels, order = polygons2masks_overlap((640, 640), seg, downsample_ratio=4)
    require(np.array_equal(labels, trace.native_masks[0]) and np.array_equal(order, trace.steps[-1].order),
            "Native overlap re-raster identity")
    fine, new_order = polygons2masks_overlap((640, 640), seg, downsample_ratio=2)
    inverse = np.argsort(new_order)
    rgb = cv2.resize(image.transpose(1, 2, 0), (160, 160), interpolation=cv2.INTER_AREA)
    (x0, x1), (y0, y1) = np.sort((transform[:2] @ np.array([[0., 1.], [0., 1.], [1., 1.]])), axis=1)
    grid = 4. * np.arange(160) + 2.
    valid = ((grid >= x0 + 2) & (grid < x1 - 2))[None, :] & ((grid >= y0 + 2) & (grid < y1 - 2))[:, None]
    values = {}
    for idx, row in enumerate(trace.native_target_rows):
        src = int(order[idx])
        require(int(row["mask_id"]) == idx + 1, "Format order")
        coarse = labels == idx + 1
        a, n, eff, peak = pooled(coarse)
        b, m, eff2, peak2 = pooled(fine == inverse[src] + 1)
        independent = np.zeros((640, 640), dtype=np.uint8)
        cv2.fillPoly(independent, [seg[src].astype(np.int32)], 1)
        solo = cv2.resize(independent, (160, 160)).astype(bool)
        require(not (coarse & ~solo).any(), "Overlap exceeds individual raster")
        diff, texture, sat = contrast(coarse, labels, rgb, valid)
        values[row["polygon_id"]] = dict(stride4=a, cells=n, effective=eff, peak=peak, stride2=b, cells2=m,
                                          effective2=eff2, peak2=peak2, independent=int(solo.sum()),
                                          color=diff, texture=texture, saturated=sat)
    return values
