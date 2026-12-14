"""Even-odd Polygon intersections with a stride-8 grid in image edge coordinates."""
import numpy as np

from tools.exp18.common import require


def coverage(poly, bins=80, step=8, *, occluders=()):
    """Integrate the clipped horizontal scanline width exactly between all topology/column changes."""
    xy = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    require(len(xy) >= 3 and np.isfinite(xy).all(), "Polygon vertices")
    size = bins * step
    boundary = np.linspace(0., size, bins + 1)
    low_box, high_box = xy.min(0), xy.max(0)
    others = [np.asarray(p, dtype=float).reshape(-1, 2) for p in occluders
              if np.all(np.minimum(high_box, np.max(p, 0)) > np.maximum(low_box, np.min(p, 0)))]
    shapes = [xy, *others]
    a = np.concatenate(shapes)
    b = np.concatenate([np.roll(p, 1, axis=0) for p in shapes])
    owners = np.repeat(np.arange(len(shapes)), [len(p) for p in shapes])
    nonhorizontal = a[:, 1] != b[:, 1]
    a, b, owners = a[nonhorizontal], b[nonhorizontal], owners[nonhorizontal]
    low, high = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    slope = (a[:, 0] - b[:, 0]) / (a[:, 1] - b[:, 1])
    bias = a[:, 0] - slope * a[:, 1]
    # Split on vertices, cell borders, and any proper self-intersections. Horizontal
    # edges have measure zero and are represented by their adjacent endpoint heights.
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (boundary[:, None] - bias) / slope
        columns = y[(low < y) & (y < high)]
        i, j = np.triu_indices(len(a), k=1)
        z = (bias[j] - bias[i]) / (slope[i] - slope[j])
    crossings = z[(np.maximum(low[i], low[j]) < z) & (z < np.minimum(high[i], high[j]))]
    knots = np.concatenate((boundary, low, high, columns, crossings))
    knots = np.unique(np.round(knots[(knots >= 0) & (knots <= size)], 10))
    mid = (knots[1:] + knots[:-1]) / 2
    active = (mid[:, None] >= low) & (mid[:, None] < high)
    count = active.sum(1)
    require(not np.any(count % 2), "Odd scanline intersection count")
    yidx, edge = np.nonzero(active)
    row = yidx[::2]
    values = slope[edge] * mid[yidx] + bias[edge]
    order = np.lexsort((values, yidx))
    if not others:
        left, right = values[order].reshape(-1, 2).T
    else:
        # An instance loses overlap to every later mask in the native (descending-area)
        # order. XOR per contour handles concavities and even-odd self-intersections.
        events = owners[edge[order]]
        inside = np.bitwise_xor.accumulate((events[:, None] == np.arange(len(shapes))).astype(np.uint8), axis=0)
        keep = np.flatnonzero(inside[:, 0] & ~np.any(inside[:, 1:], axis=1))
        xs, idx = values[order], yidx[order]
        require(np.array_equal(idx[keep], idx[keep + 1]), "Open Polygon interval")
        row, left, right = idx[keep], xs[keep], xs[keep + 1]
    width = np.minimum(boundary[1:], right[:, None]) - np.maximum(boundary[:-1], left[:, None])
    result = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(result, np.minimum(bins - 1, (mid[row] // step).astype(int)),
              width.clip(min=0.) * np.diff(knots)[row, None])
    eps = 1e-8
    require((result >= 0).all() and (result <= step**2 + eps).all(), "Cell area exceeds frame")
    result[result < eps] = 0.
    return result


def weigh(binary, polygon, occluders=()):
    require(binary.shape == (160, 160), "Expected native overlap raster")
    ras = binary.reshape(80, 2, 80, 2).sum(axis=(1, 3), dtype=float)
    inter = coverage(polygon, occluders=occluders)
    r, c = ras.sum(), inter.sum()
    p = ras / r if r else ras
    q = inter / c if c else inter
    info = dict(cells=int(np.count_nonzero(p)), cells_cont=int(np.count_nonzero(q)),
                effective=float(1. / (p*p).sum()) if r else 0.,
                effective_cont=float(1. / (q*q).sum()) if c else 0.,
                area4=float(r*16), area_cont=float(c), tv=float(np.abs(p-q).sum()*.5) if r and c else None,
                peak=float(p.max()), peak_cont=float(q.max()))
    return p, q, info
