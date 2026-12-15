"""CPU-only fixture for shared validation clones and GC state across normal and failed passes."""
import gc
import io
import json
import random
import weakref
from contextlib import redirect_stdout
from unittest import TestCase,main
import torch
from tools.exp17.formal.rng import capture_rng,rng_equal
from .boundary import evaluate


class Boundary(TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        self.kw = dict(epoch=5,checkpoint_path=None,role_state_sha256={})
        self.adapter = object()

    def test_unreachable_clones(self):
        live = torch.tensor([1.,2.,3.])
        original = live.clone()
        out = {k:1 for k in ("MASTER_STANDARD","MASTER_FIXED","EMA_STANDARD","EMA_FIXED")}
        for initial in (True,False):
            (gc.enable if initial else gc.disable)()
            refs = []
            def run(adapter,**kw):
                self.assertIs(adapter,self.adapter)
                self.assertEqual(kw,self.kw)
                gc.disable()
                for _ in out:
                    module = torch.nn.Identity()
                    module.forward = module.forward
                    module.register_buffer("weights",live.clone())
                    refs.append(weakref.ref(module))
                return out
            state = capture_rng()
            with redirect_stdout(io.StringIO()) as stream:
                self.assertIs(evaluate(run,self.adapter,**self.kw),out)
            data = json.loads(stream.getvalue().removeprefix("VAL_RECLAIM "))
            self.assertTrue(all(r() is None for r in refs))
            self.assertTrue(torch.equal(original,live))
            self.assertFalse(torch.cuda.is_initialized() or data["gc_after_val"])
            self.assertTrue(rng_equal(state,capture_rng()))
            self.assertEqual((data["gc_entry"],data["gc_exit"],gc.isenabled()),(initial,)*3)

    def test_exception_keeps_policy(self):
        gc.enable()
        def fail(adapter,**kw):
            gc.disable()
            raise RuntimeError("Interrupted pass")
        with self.assertRaisesRegex(RuntimeError,"Interrupted pass"):
            evaluate(fail,self.adapter,**self.kw)
        self.assertTrue(gc.isenabled())

    def test_reject_mutating_cleanup(self):
        from unittest.mock import patch
        state = random.getstate()
        self.addCleanup(random.setstate,state)
        def mutate():
            random.random()
            return {}
        with patch("tools.exp18.data.release_cpu_memory",side_effect=mutate),self.assertRaisesRegex(
                ValueError,"Cleanup altered RNG"):
            evaluate(lambda *a,**kw:None,self.adapter,**self.kw)


if __name__=="__main__":
    main()
