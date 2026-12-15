"""A03 load and verify only the explicitly admitted TRAIN derivatives."""
from pathlib import Path

from tools.exp18.common import require, sha256


def pair_files(cfg,index,key,verified):
    record = index.by_polygon[key]
    source = index.train[record["source_id"]]
    rel = Path(source["native_image_relative"])
    require(record["split"]==source["split"]=="train" and len(rel.parts)==3 and rel.parts[:2]==("images","base")
            and record["a_sha256"]==source["a_sha256"] and record["source_size"]==source["source_size"],
            "A03 TRAIN path")
    paths = {"a":Path(cfg["release"])/"dataset"/rel}
    for kind in ("n","source_valid_mask","n_valid_mask"):
        paths[kind] = Path(cfg["runtime_assets"][record[kind+"_sha256"]])
    for kind,path in paths.items():
        pin = record[kind+"_sha256"]
        require(path.is_absolute() and not {"test","tests","val","..","损伤训练数据集"}.intersection(
            p.lower() for p in path.parts) and path.resolve(strict=True)==path and path.is_file(),"Derived TRAIN only")
        if path not in verified:
            verified[path]=sha256(path)
        require(verified[path]==pin,"A03 asset changed")
    return paths


def verify_again(verified):
    require(all(sha256(p)==pin for p,pin in verified.items()),"TRAIN derivative changed during audit")


def rgb_delta(cfg,index,rows,keys,verified):
    """Cache RGB difference sums on the original grid. Reproduce the P6 same-pair background exactly."""
    import numpy as np
    from PIL import Image
    from scripts.pcss_phase6.coverage_pairs import local_diagnostic
    by_source = {}
    for key in keys:
        by_source.setdefault(rows[key]["source"],[]).append(key)
    cached = {}
    for source, subset in by_source.items():
        native = index.train[source]
        images = {}
        for key in subset:
            files=pair_files(cfg,index,key,verified)
            if not images:
                first = files
                for k,v in files.items():
                    with Image.open(v) as im:
                        require(list(im.size)==native["source_size"],"A03 dimensions")
                        images[k]=im.copy()
            require(first==files,"Multiple A/N/Valid identities for one source")
            others = [item["coordinates"] for item in native["native_labels"] if item["polygon_id"]!=key]
            region = np.asarray(index.by_polygon[key]["source_coordinates"],dtype=float)
            metrics,_ = local_diagnostic(images,region,others)
            require(all(metrics[k]==v for k,v in rows[key]["screen"].items()),"A03 foreground/context mismatch")
        a,n = (np.asarray(images[k].convert("RGB"),dtype=np.int16) for k in ("a","n"))
        cached[source] = np.abs(a-n).sum(axis=2,dtype=np.uint16)
    return cached
