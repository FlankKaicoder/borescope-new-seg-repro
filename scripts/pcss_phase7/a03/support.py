"""Local D03 negative support. All geometry is a subset of the original transformed annotation."""
from tools.exp18.common import require


def semantic_support(mask, semantic, ordinal, cls):
    """Reproduce native BCEDiceLoss's present-masked target and nearest 160 -> 80."""
    import numpy as np
    require(mask.shape==semantic.shape==(160,160) and 0<=cls<=6 and ordinal>=0,"Native raster dimensions")
    owner = mask == ordinal+1
    require((semantic[owner] == cls).all(),"Wrong foreground class, including class zero")
    native = (mask!=0) & (semantic==cls) & owner
    return native[::2,::2], native.reshape(80,2,80,2).all(axis=(1,3))


def full_cells(values):
    require(values.shape==(640,640),"Input frame")
    return values.reshape(80,8,80,8)


def distances(contour,x,y):
    import cv2
    import numpy as np
    poly = np.ascontiguousarray(contour,dtype=np.float32)
    return np.fromiter((cv2.pointPolygonTest(poly,(float(i)*8+4.,float(j)*8+4.),True)
                        for i,j in zip(x,y,strict=True)),dtype=float,count=len(x))


def local_support(mask, semantic, ordinal, cls, valid, polygons, key, diff, bg_mean):
    """No target dilation. Require a complete inscribed 8 px square and all original GT exclusion."""
    import math
    import numpy as np
    nearest, owned = semantic_support(mask,semantic,ordinal,cls)
    require(np.isfinite(bg_mean) and 0<=bg_mean<=255 and np.isfinite(diff).all(),"Missing edit reference")
    common = full_cells(valid).all(axis=(1,3))
    delta = full_cells(diff).mean(axis=(1,3),dtype=np.float64)
    # Distance greater than half the cell diagonal certifies the full square, even at oblique edges.
    radius = math.sqrt(32)
    y,x = np.where(owned & common)
    inside = distances(polygons[key],x,y)>radius
    other_clear = np.ones(len(x),dtype=bool)
    for peer,contour in polygons.items():
        if peer != key:
            other_clear &= distances(contour,x,y)<-radius
    safe = inside & other_clear
    edited = safe & (delta[y,x]>bg_mean)
    raw_select = y*80+x
    rows = raw_select[edited].tolist()
    require(len(rows)==len(set(rows)) and all(0<=k<6400 for k in rows),"Support mapping")
    return dict(native160=int((mask==ordinal+1).sum()),native80=int(nearest.sum()),owned=int(owned.sum()),
                common=int(common[owned].sum()),inside=int(inside.sum()),other_excluded=int((inside&~other_clear).sum()),
                geometric=int(safe.sum()),changed=len(rows),pixels=rows)


def synthetic():
    import numpy as np
    gt=np.asarray([[0,0],[40,0],[40,40],[0,40]],np.float32)
    valid=np.ones((640,640),bool)
    diff=np.full((640,640),20.,np.float32)
    mask=np.zeros((160,160),np.int16)
    labels=np.zeros_like(mask)
    mask[:10,:10]=1
    def run(**kwargs):
        options = dict(mask=mask,semantic=labels,ordinal=0,cls=0,valid=valid,polygons={"k":gt},key="k",
                       diff=diff,bg_mean=10.)
        options.update(kwargs)
        return local_support(**options)
    r=run()
    require(r["native80"]==25 and r["geometric"]==9 and r["changed"]==9, "Background cannot be Burn")
    require(run(bg_mean=20.)["changed"]==0, "No edit evidence")
    valid[8,8]=False
    require(run()["changed"]==8,"Partial valid should be rejected")
    dropped=np.asarray([[17,17],[23,17],[23,23],[17,23]],np.float32)
    require(run(polygons={"k":gt,"dropped":dropped})["changed"]<8,"Overlapping dropped GT")
    small=np.zeros_like(mask)
    small[3,3]=1
    require(run(mask=small)["native80"]==0,"No forced survival")
    small[4:6,4:6]=1
    require(run(mask=small)["changed"]==1,"Do not dilate single cell")
    return "PASS_A03_SUPPORT_SYNTHETIC"


if __name__=="__main__":
    print(synthetic())
