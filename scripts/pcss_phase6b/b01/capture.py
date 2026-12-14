"""B01. Extend the sealed Phase 6A reducer without changing its prediction view."""
from collections import deque
import sys
from unittest.mock import patch

from scripts.pcss_phase6.evaluation import replay

original_factory = replay.capture_factory


def geometry_factory(base_factory, records):
    from tools.exp18.validation import _numpy
    from ultralytics.utils import nms
    import numpy as np

    historical = original_factory(base_factory, records)

    def factory(*args, **kwargs):
        base = historical(*args, **kwargs)
        pending = deque()

        class CaptureGeometry(base):
            def postprocess(self, preds):
                replay.require(not pending, "Previous batch not consumed")
                native = nms.non_max_suppression

                def track(prediction, *params, **opts):
                    raw = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
                    replay.require(opts["nc"] == 7 and not opts["end2end"] and opts["multi_label"]
                                   and raw.shape[1] == 43 and opts["max_det"] == 300
                                   and tuple(params) == (.001, .7), "Unregistered dense view")
                    # Native NMS converts xywh to xyxy in place. Copy BEFORE the native call.
                    xywh_scores = _numpy(raw[:, :11].transpose(1, 2)).copy()
                    out, indices = native(prediction, *params, **opts, return_idxs=True)
                    for rows, kept, tensor in zip(xywh_scores, indices, out, strict=True):
                        ids = _numpy(kept).reshape(-1).astype(np.int64)
                        det = _numpy(tensor)
                        replay.require(np.isfinite(rows).all() and len(ids) == len(det)
                                       and np.array_equal(rows[ids, 4 + det[:, 5].astype(int)], det[:, 4]),
                                       "NMS index/score mismatch")
                        pending.append((rows, ids))
                    return out

                with patch.object(nms, "non_max_suppression", track):
                    result = super().postprocess(preds)
                replay.require(len(result) == len(pending), "Wrong NMS batch")
                return result

            def _process_batch(self, prediction, target):
                native = super()._process_batch(prediction, target)
                raw, keep = pending.popleft()
                item = records[-1]
                item.update(
                    pred_xyxy=_numpy(prediction["bboxes"]).copy(),
                    gt_xyxy=_numpy(target["bboxes"]).copy(),
                    raw_xywh_scores=raw, kept_anchor=keep,
                    ori_shape=np.asarray(target["ori_shape"], dtype=np.int64),
                    net_shape=np.asarray(target["imgsz"], dtype=np.int64),
                    ratio_pad=np.asarray(target["ratio_pad"], dtype=np.float64),
                )
                replay.require(len(keep) == len(item["conf"]), "Prediction count changed after NMS")
                return native

        return CaptureGeometry
    return factory


if __name__ == "__main__":
    # Defer native imports until after stdout redirection in replay.main.
    with patch.object(replay, "capture_factory", geometry_factory):
        replay.main()
