"""Pure local checks, entirely synthetic unless the TRAIN manifest path is supplied explicitly."""
import argparse
import random
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from .continuous import coverage, weigh
from .geometry import area, clip, pooled, visibility
from .layouts import sources
from .representative import observe_affine
from tools.exp18.common import require


def rect(x, y, X, Y):
    return np.array([[x, y], [X, y], [X, Y], [x, Y]], dtype=float)


def synthetic():
    require(visibility(rect(-5, 0, 5, 10))["visibility"] == .5, "Edge")
    require(coverage([[0, 0],[5, 0],[0, 5]]).sum() == 12.5, "Triangle")
    require(coverage([[0, 0],[8, 0],[0, 8],[8, 8]]).sum() == 32, "Even-odd")
    require(coverage(rect(-8, -8, 8, 8)).sum() == 64, "Clip")
    a = rect(0, 0, 16, 16)
    require(coverage(a, occluders=[a]).sum() == 0, "Fully covered")
    w = coverage(a, occluders=[rect(0, 0, 8, 16), rect(0, 0, 16, 8)])
    require(w[1, 1] == w.sum() == 64, "Overlapping later shapes")
    binary = np.zeros((160,160), bool)
    binary[:2, :2] = True
    require(pooled(binary) == (4, 1, 1., 1.), "Stride-4 normalization")
    p, q, info = weigh(binary, rect(0,0,8,8))
    require(np.array_equal(p, q) and info["tv"] == 0., "Equal spatial weights")
    fine = np.repeat(np.repeat(binary, 2, axis=0), 2, axis=1)
    require(pooled(fine) == (16, 1, 1., 1.), "Stride-2 normalization")
    rng = np.random.default_rng(42)
    for _ in range(100):
        x, y = rng.integers(0, 80, size=2)
        a, b = rect(x,y,x+20,y+40), rect(40,80,60,140)
        remaining = coverage(a,occluders=[b]).sum()+coverage(b,occluders=[a]).sum()
        require(remaining == 2000-2*max(0,min(x+20,60)-max(x,40))*max(0,min(y+40,140)-max(y,80)),
                "Rectangle overlap")
    for _ in range(300):
        t = np.arange(10) * np.pi / 5
        poly = np.stack((np.cos(t),np.sin(t)),axis=1)*rng.uniform(1,700,(10,1)) + rng.uniform(-50,790,2)
        cells = coverage(poly)
        require(abs(cells.sum() - area(clip(poly))) < 1e-6, "Independent global integration")
        for y, x in rng.integers(0,80,(6,2)):
            reference = area(clip(poly,(x*8,y*8,x*8+8,y*8+8)))
            require(abs(reference - cells[y,x]) < 1e-6, "Independent cell clip")

    def draw(self, labels):
        return [random.uniform(.1,.2) for _ in range(8)]

    random.seed(42)
    baseline = draw(None, None)
    random.seed(42)
    fake = SimpleNamespace(capture=SimpleNamespace(trace=SimpleNamespace()))
    observed = observe_affine(draw)(fake, None)
    require(observed == baseline == [.1+.1*x for x in fake.capture.trace.b02_draws], "Original RNG")
    print("Synthetic geometry and random draw invariance PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    synthetic()
    if args.source:
        verified = 0
        for items in sources(args.source.resolve()).values():
            for item in items:
                xy = item["xy"]
                ref = area(xy)
                require(abs(coverage(xy).sum() - ref) <= max(ref * 1e-5, .001), "Source integral")
                verified += 1
        require(verified == 1266, "TRAIN coverage")
        print("Verified all 1266 TRAIN integrals")
