import json
from pathlib import Path
import unittest

import numpy as np

from crn import Network, geometry


class OriginalCRNNRegression(unittest.TestCase):
    def test_original_reference(self):
        cases = json.loads((Path(__file__).parent/'reference/original.json').read_text())
        for name, case in cases.items():
            model = Network(case['spec'])
            p = model.theta
            np.testing.assert_allclose(model.response(p,np,12),case['output'],rtol=2e-7,atol=1e-8)
            for method in ('analytic','ad','fd'):
                with self.subTest(network=name,method=method):
                    j,q = model.derivatives(method,p,np.array(case['v']))
                    fim,_ = geometry(j,q)
                    np.testing.assert_allclose(j,case['J'],atol=1e-6,rtol=2e-6)
                    np.testing.assert_allclose(fim,case['F'],atol=2e-6,rtol=3e-6)
                    np.testing.assert_allclose(q,case['Avv'],atol=2e-6,rtol=3e-6)
