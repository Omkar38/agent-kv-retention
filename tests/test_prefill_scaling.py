"""Tests for the prefill scaling fit used to project B beyond measured contexts."""
import unittest

import pandas as pd

from experiments.fit_prefill_scaling import (
    MIN_DISTINCT_CONTEXTS,
    fit,
    load,
    parse_contexts,
    predict,
    quadratic_share,
)


def synthetic(const, lin, quad, contexts, repeats=3):
    rows = []
    for n in contexts:
        t = const + lin * n + quad * n * n
        for _ in range(repeats):
            rows.append({"context_tokens": n, "prefill_time_s": t})
    return pd.DataFrame(rows)


class FitTests(unittest.TestCase):
    def test_recovers_known_coefficients(self):
        f = fit(synthetic(0.01, 8e-5, 1.5e-9, [1024, 4096, 16384, 32768, 65536]))
        self.assertAlmostEqual(f["const_s"], 0.01, places=4)
        self.assertAlmostEqual(f["linear_s_per_token"], 8e-5, places=9)
        self.assertAlmostEqual(f["quadratic_s_per_token2"], 1.5e-9, places=13)
        self.assertGreater(f["r_squared"], 0.9999)

    def test_purely_linear_data_yields_negligible_quadratic_term(self):
        f = fit(synthetic(0.0, 1e-4, 0.0, [1024, 2048, 4096, 8192]))
        self.assertLess(abs(f["quadratic_s_per_token2"]), 1e-15)
        self.assertLess(quadratic_share(f, 8192), 1e-6)

    def test_quadratic_share_grows_with_context(self):
        f = fit(synthetic(0.01, 8e-5, 1.5e-9, [1024, 4096, 16384, 65536]))
        self.assertLess(quadratic_share(f, 4096), 0.25)
        self.assertGreater(quadratic_share(f, 65536), 0.40)

    def test_prediction_matches_closed_form(self):
        f = fit(synthetic(0.02, 5e-5, 2e-9, [1000, 10000, 50000]))
        self.assertAlmostEqual(predict(f, 20000), 0.02 + 5e-5 * 20000 + 2e-9 * 20000**2, places=6)

    def test_too_few_distinct_contexts_rejected(self):
        frame = synthetic(0.0, 1e-4, 0.0, [1024, 2048])
        with self.assertRaises(ValueError) as ctx:
            load_frame(frame)
        self.assertIn(str(MIN_DISTINCT_CONTEXTS), str(ctx.exception))

    def test_nonpositive_and_missing_values_rejected(self):
        bad = pd.DataFrame({"context_tokens": [1024, 2048, -1], "prefill_time_s": [0.1, 0.2, 0.3]})
        with self.assertRaises(ValueError):
            load_frame(bad)
        missing = pd.DataFrame({"context_tokens": [1024, 2048, 4096]})
        with self.assertRaises(ValueError):
            load_frame(missing)

    def test_parse_contexts(self):
        self.assertEqual(parse_contexts("1024, 4096 ,122065"), [1024, 4096, 122065])
        for bad in ("", "0", "-5", "abc"):
            with self.assertRaises(ValueError):
                parse_contexts(bad)


def load_frame(frame: pd.DataFrame):
    """Exercise load()'s validation without touching the filesystem twice."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.csv"
        frame.to_csv(path, index=False)
        return load(path)


if __name__ == "__main__":
    unittest.main()
