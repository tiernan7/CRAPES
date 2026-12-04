import unittest
import numpy as np
from crn import Network, geometry, geodesic

class TestDerivatives(unittest.TestCase):
    def test_decay(self):
        spec=dict(species=['A'],initial=[2.],observe=['A'],sigma=.5,times=[0,.4,1],
                  reactions=[dict(reactants={'A':1},products={},k=.7)])
        model=Network(spec)
        u=.7*model.t
        y=4*np.exp(-u)
        for method in ('analytic','ad','fd'):
            j,q=model.derivatives(method,model.theta,np.ones(1))
            np.testing.assert_allclose(j[:,0],-u*y,atol=1e-6)
            np.testing.assert_allclose(q,(u**2-u)*y,atol=1e-6)
        sol=geodesic(model,'analytic',model.theta,np.ones(1),.02)
        self.assertAlmostEqual(sol.t[-1],.02)

    def test_conserved_structure(self):
        spec=dict(species=['A','B'],initial=[1.,.3],observe=['A','B'],sigma=[.1,.3],
                  times=[.1,.4],composition=[[1,1]],learn_structure=True,
                  reactions=[dict(reactants={'A':1},products={'B':1},k=.7)])
        model=Network(spec)
        v=np.array([.6,.8])
        ref=model.derivatives('analytic',model.theta,v)
        for method in ('ad','fd'):
            j,q=model.derivatives(method,model.theta,v)
            np.testing.assert_allclose(j,ref[0],atol=2e-6)
            np.testing.assert_allclose(q,ref[1],atol=2e-6)
        self.assertIsNone(geometry(np.ones((2,2)),np.ones(2))[1])
