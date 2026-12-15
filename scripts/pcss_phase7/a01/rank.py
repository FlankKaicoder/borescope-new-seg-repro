"""Audit the exact B05 PCA support. Preserve its strict sign gate and report numerical rank separately."""

import numpy as np

from tools.exp18.common import require

DIM = 64
SAMPLES = 16384
SUPPORT = [232, 75, 102, 150, 35, 20, 402]
CHANNELS = {"L2": 64, "L4": 128, "L6": 128, "L10": 256, "L16": 64, "L19": 128, "fuse": 64, "cv2": 64}
OUTCOMES = ("guess", "region_correct", "iou", "dice", "balanced_fg_bg", "sensitivity", "specificity")
MISSING = "NO_PCA64"
WEAK = "PCA64_NEAR_NULL"
OK = "PCA64"


def spectrum(eigenvalues, sample_count, layer):
    """Ascending eigenvalues of the unscaled, centered fit scatter matrix, in float64."""
    v = np.asarray(eigenvalues, dtype=np.float64)
    c = CHANNELS[layer]
    require(sample_count == SAMPLES and v.shape == (c,) and np.isfinite(v).all()
            and (np.diff(v) >= 0).all() and v[-1] >= 0, "Invalid PCA sample or spectrum")
    tol = float(c*np.finfo(np.float64).eps*v[-1])
    require(v[0] >= -SAMPLES*np.finfo(np.float64).eps*v[-1], "Scatter matrix is materially indefinite")
    rank = int(np.count_nonzero(v > tol))
    # Retain the B05 threshold literally, also when its 64th eigenvalue is positive but very small.
    status = MISSING if v[-DIM] <= 0 else WEAK if rank < DIM else OK
    return dict(readout=status, effective_rank=rank, channels=c, rank_tol=tol,
                lambda_min=float(v[0]), lambda_64=float(v[-DIM]), lambda_max=float(v[-1]))


def analyze(x, records, gt, valid, layer, ref):
    """Preflight the original fixed sample, then use the unmodified B05 implementation if feasible."""
    import torch

    require(ref.DIM == DIM and ref.SEED == 42 and x.device.type == "cpu" and x.size(-1) == CHANNELS[layer],
            "Historical projection settings changed")
    fit = torch.tensor([r["side"] == "fit" for r in records], dtype=torch.bool)
    fg, bg = gt & valid, (~gt) & valid
    usable = (fg.sum(1) > 0) & (bg.sum(1) > 0)
    selected = (fit & usable)[:, None] & valid
    pop = selected.view(-1).nonzero().flatten()
    require(len(pop) >= SAMPLES, "Insufficient fit sample")
    samples = pop[torch.randperm(len(pop), generator=torch.Generator().manual_seed(ref.SEED))[:SAMPLES]]
    matrix = x.reshape(-1, x.size(-1))[samples].double()
    centered = matrix - matrix.mean(0)
    # Same eigensolver, including eigenvectors. eigvalsh may take a different numerical path.
    val, _ = torch.linalg.eigh(centered.T @ centered)
    eig = val.tolist()
    report = spectrum(eig, len(samples), layer)
    train = fit & usable
    classes = torch.tensor([r["cls"] for r in records])
    holdout = [row for row, ok in zip(records, ((~fit) & usable).tolist(), strict=True) if ok]
    sizes = dict(fit_rois=int(train.sum()), holdout_rois=len(holdout), pca_sample=len(samples),
                 fit_support=torch.bincount(classes[train], minlength=7).tolist())
    require(sizes == dict(fit_rois=1016, holdout_rois=248, pca_sample=SAMPLES, fit_support=SUPPORT),
            "Readout population")
    if report["readout"] == MISSING:
        result = [dict(**r, **dict.fromkeys(OUTCOMES)) for r in holdout]
        details = dict(**sizes, pca_fraction=None)
    else:
        result, details = ref.linear_readout(x, records, gt, valid)
        require(all(details[k] == v for k, v in sizes.items())
                and abs(details["pca_fraction"]-float(val[-DIM:].sum()/val.sum())) < 1e-12,
                "B05 projection changed")
    return result, dict(**details, **report, eigenvalues=eig)
