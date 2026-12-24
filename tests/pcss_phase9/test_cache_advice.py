import unittest
from scripts.pcss_phase9.cache_advice import allowed,gap
from scripts.pcss_phase9.rotation import PCH
from scripts.pcss_phase9.policy import GIB


class CacheAdvice(unittest.TestCase):
    def test_only_job_members(self):
        for name in [PCH,'run/checkpoints/E045.pt','run/val/045_MASTER_FIXED.npz']:
            self.assertTrue(allowed(name))
        for name in ['../run/checkpoints/E045.pt','run/checkpoints/E045.json','run/log.json','run/val/045_MASTER_FIXED.json',
                     '/tmp/other.pt','run/val/045_OTHER_FIXED.npz','run/data/../x.pt',PCH+'~']:
            self.assertFalse(allowed(name))

    def test_cgroup(self):
        self.assertEqual(gap({'available':20*GIB-3}),3)
        self.assertEqual(gap({'available':21*GIB}),0)
