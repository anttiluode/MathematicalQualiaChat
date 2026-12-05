import unittest
import numpy as np
from geometry import procrustes, fit_geometry, compare_dynamics
class Tests(unittest.TestCase):
    def test_consistent_frames_close(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(48,6))
        r=np.linalg.qr(rng.normal(size=(6,6)))[0]
        s=np.linalg.qr(rng.normal(size=(6,6)))[0]
        basis,h,null,m=fit_geometry([x,x@r,x@s],np.arange(36),np.arange(36,48),6,19,1)
        np.testing.assert_allclose(h,np.eye(6),atol=1e-10)
        self.assertTrue(all(e["test_cos"]>.999 for e in m["edges"]))
        self.assertGreater(np.median(m["null_distances"]),.1)
    def test_procrustes_row_orientation(self):
        x=np.eye(2); r=np.array([[0,1],[-1,0]])
        np.testing.assert_allclose(procrustes(x,x@r)[0],r)
    def test_known_complex_modes(self):
        r=np.array([[0,1],[-1,0.]])
        m=compare_dynamics(.9*r,r,np.stack([np.eye(2),-np.eye(2)]))
        self.assertAlmostEqual(m["radius"],.9)
        self.assertEqual(m["complex_count"],2)
        self.assertAlmostEqual(m["phase_error"],0)
        self.assertAlmostEqual(m["polar_error"],0)
        self.assertGreater(m["phase_identity_error"],1)
    def test_real_stable_no_rotation(self):
        a=np.diag([.9,.5])
        m=compare_dynamics(a,np.eye(2),np.stack([np.eye(2)]))
        self.assertEqual(m["complex_count"],0)
        self.assertAlmostEqual(m["radius"],.9)
    def test_word_displacement_is_not_center(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(48,6))
        _,h,_,m=fit_geometry([x,x,x],np.arange(36),np.arange(36,48),6,9,2)
        self.assertLess(max(m["word_displacement"]),1e-10)
if __name__=="__main__":unittest.main()
