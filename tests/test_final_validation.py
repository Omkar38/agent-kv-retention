import unittest
import numpy as np
from src.costs import CostModel
from src.final_validation import EmpiricalTTL, choose_policy, lambda_ttl


class FinalValidationTests(unittest.TestCase):
    def test_empirical_objectives_match_brute_force(self):
        sample = np.array([0., 1., 1., 1., 10., 500.])
        model = EmpiricalTTL(cap_s=300).fit(["a"]*len(sample), sample)
        cost = CostModel()
        ctx = np.array([10000., 100000., 500000.])
        taus = model.stats["a"][0]
        for objective in ("full_timeout", "actual_hold"):
            expected = []
            for x in ctx:
                hold = taus if objective == "full_timeout" else np.minimum(taus[:, None], sample).mean(1)
                risk = cost.c(x)*hold + cost.B(x)*(sample > taus[:, None]).mean(1)
                expected.append(taus[np.argmin(risk)])
            np.testing.assert_allclose(model.predict(["a"]*len(ctx), ctx, cost, objective), expected)

    def test_joint_selection_includes_prediction_free(self):
        cost = CostModel()
        ctx = np.full(4, 100000.)
        T = np.array([1., 10., 100., 200.])
        b = cost.break_even(ctx)
        p = np.array([.9, .8, .2, .1])
        chosen = choose_policy(p, T, ctx, cost)
        actual = cost.cost(lambda_ttl(p,b,chosen["lambda"],chosen["threshold"]),T,ctx).sum()
        self.assertLessEqual(actual, cost.cost(b,T,ctx).sum()+1e-10)

    def test_bounds(self):
        b = 10.
        T = np.r_[np.geomspace(.0001,10000,2000), b]
        for lam in (.1,.25,.5,.75,1.):
            for p in (np.zeros_like(T),np.ones_like(T)):
                ttl = lambda_ttl(p,b,lam,.5)
                ratio = (np.minimum(T,ttl)+b*(T>ttl))/np.minimum(T,b)
                self.assertLessEqual(ratio.max(),1+1/lam+1e-10)
            ttl = lambda_ttl((T>=b).astype(float),b,lam,.5)
            ratio = (np.minimum(T,ttl)+b*(T>ttl))/np.minimum(T,b)
            self.assertLessEqual(ratio.max(),1+lam+1e-10)


if __name__ == "__main__":
    unittest.main()
