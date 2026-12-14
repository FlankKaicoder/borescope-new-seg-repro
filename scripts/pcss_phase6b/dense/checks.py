"""Framework-free interface checks only. Does not construct a model or touch experiment data."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import adapter as a


def criterion(epoch):
    return NS(**a.clock(epoch), assigner=NS(topk=10,topk2=10),hyp=NS(epochs=200))


class Synthetic(unittest.TestCase):
    def test_dense_mapping(self):
        target = {"model.1.conv":1,"model.23.cv2.w":2,"region_projection.bias":3}
        reference = dict(target, **{n+"w":4 for n in a.ONE})
        live, omitted = a.dense_state(reference,target)
        self.assertEqual(live,target)
        self.assertEqual(len(omitted),3)
        for bad in ([*target,"fake"], list(target)[:-1], list(reference)):
            with self.assertRaises(ValueError):
                a.dense_state(reference,dict.fromkeys(bad))

    def test_no_fake_gain(self):
        for n in (0,1,5,195,200):
            self.assertEqual(a.verify_clock(criterion(n),n),a.clock(n))
        for n in (-1, True, 201, 1.0):
            with self.assertRaises(ValueError):
                a.clock(n)
        for key,val in (("o2m",1.),("o2o",0.),("one2one",None),("dense_gain",.99),("updates",False)):
            c = criterion(0)
            setattr(c,key,val)
            with self.assertRaises(ValueError):
                a.verify_clock(c,0)

    def test_single_epoch_credit(self):
        obj = NS(ema=NS(updates=0),scheduler=NS(last_epoch=-1),model=NS(criterion=criterion(0)))
        def checked(model, epoch):
            return a.verify_clock(model.criterion,epoch)
        with patch.object(a,"criterion_state",checked):
            for e in range(1,201):
                obj.scheduler.last_epoch, obj.ema.updates = e-1, e*21-1
                with self.assertRaises(ValueError):
                    a.close_epoch(obj,e)
                obj.ema.updates += 1
                self.assertEqual(a.close_epoch(obj,e),a.clock(e))
                with self.assertRaises(ValueError):
                    a.close_epoch(obj,e)
                if e%5 == 0:
                    saved = a.clock(e)
                    obj.model.criterion = criterion(0)
                    for k,v in saved.items():
                        setattr(obj.model.criterion,k,v)
                    self.assertEqual(checked(obj.model,e),saved)

    def test_invalid_restore(self):
        b = dict(objective=a.OBJECTIVE,prediction_view="one_to_many")
        p = dict(scheduler=dict(last_epoch=4),ema=dict(updates=105,state={"model.1.w":1}),state={"model.1.w":1},
                 optimizer_names=[["model.1.w"]],criterion=a.clock(5),model_config=dict(end2end=False),
                 policy=dict(objective=a.OBJECTIVE,end2end=False))
        self.assertIs(a.validate_payload(p,b,5),p)
        for key, sub, val in (("policy","objective","other"),("model_config","end2end",True),
                              ("criterion","updates",4),("criterion","o2o",0.),("criterion","dense_gain",1),
                              ("ema","updates",104),("state","model.23.one2one_cv2.value",0)):
            bad = deepcopy(p)
            bad[key][sub] = val
            with self.assertRaises(ValueError):
                a.validate_payload(bad,b,5)

    def test_route_rollback(self):
        from tools.pcss_phase5 import eval as evaluation
        def view():
            return (a.engine.initialize,a.p5._native_forward,evaluation.select_prediction_view,
                    a.rt.criterion_state,a.rt.close_epoch,a.rt._policy,a.rt._read_checkpoint,a.rt.diagnose)
        prior = view()
        worker=NS(prepare=lambda args:dict(config=args,schedule="H200",architecture="yolo26n-seg"),
                  binding=lambda rule,stage:dict(stage=stage,approval_sha256=a.digest(rule),prediction_view="one_to_many"))
        old = worker.prepare,worker.binding
        with self.assertRaisesRegex(RuntimeError,"fixture"):
            with a.installed(worker=worker):
                self.assertTrue(all(o is not n for o,n in zip(prior,view(),strict=True)))
                for seed in (42,142):
                    for prefix in (None,{"sha256":"b"*64}):
                        cfg = dict(seed=seed,prefix=prefix)
                        policy = worker.prepare(cfg)
                        self.assertNotIn("objective", cfg)
                        self.assertEqual(policy["config"],dict(cfg,objective=a.OBJECTIVE))
                        self.assertEqual(worker.binding(policy,"formal")["architecture"],a.ARCH)
                with self.assertRaises(ValueError):
                    with a.installed():
                        pass
                raise RuntimeError("fixture")
        self.assertEqual(prior,view())
        self.assertEqual(old,(worker.prepare,worker.binding))

    def test_independent_l1(self):
        source = Path(__file__).with_name("l1.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = {node.func.attr for node in ast.walk(tree)
                 if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
        self.assertTrue({"diagnose","restore","checkpoint"} <= calls)
        self.assertFalse({"step","update","run_epoch","export_role"} & calls)


if __name__ == "__main__":
    unittest.main()
