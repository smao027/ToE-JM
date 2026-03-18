import unittest
import numpy as np
import metrics as m


class TestAUC_RLAN_vs_Python(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 500
        x = rng.normal(size=n)

        # --- simulate survival + censoring ---
        beta = 0.8
        lam0 = 0.3
        T = rng.exponential(scale=1.0 / (lam0 * np.exp(beta * x)))
        C = rng.exponential(scale=1.0 / 0.05)  # lighter censoring to avoid all-NaN
        self.time = np.minimum(T, C).astype(float)
        self.event = (T <= C).astype(int)  # 1=event, 0=censor

        self.predtimes = np.array([1.0, 2.0, 3.0], dtype=float)

        # --- predicted survival S(t|x) for each t in predtimes ---
        self.surv_mat = np.column_stack(
            [np.exp(-lam0 * np.exp(beta * x) * t) for t in self.predtimes]
        ).astype(float)

        self.surv_vec = self.surv_mat[:, 0].copy()

    @staticmethod
    def _mask_valid(a, b):
        a = np.asarray(a, dtype=float).ravel()
        b = np.asarray(b, dtype=float).ravel()
        mask = ~(np.isnan(a) | np.isnan(b))
        return a, b, mask

    def _assert_close_vec(self, a, b, atol=0.07, name="AUC"):
        a, b, mask = self._mask_valid(a, b)
        self.assertTrue(mask.sum() > 0, f"All {name} values are NaN.\nR={a}\nPY={b}")
        diff = np.abs(a[mask] - b[mask])
        self.assertTrue(
            np.all(diff <= atol),
            f"\n{name} (R)  = {a}\n{name} (Py) = {b}\n|diff|      = {diff}\natol={atol}\n"
        )

    def _assert_close_scalar(self, a, b, atol=0.07, name="iAUC"):
        a = float(np.asarray(a, dtype=float))
        b = float(np.asarray(b, dtype=float))
        if np.isnan(a) or np.isnan(b):
            self.fail(f"{name} is NaN.\nR={a}\nPY={b}")
        self.assertTrue(
            abs(a - b) <= atol,
            f"\n{name} (R)  = {a}\n{name} (Py) = {b}\n|diff|      = {abs(a-b)}\natol={atol}\n"
        )

    def _run_compare(self, surv, atol_auc=0.07, atol_iauc=0.07):
        # ---- R via AUC_rlan (returns auc, iauc) ----
        auc_r, iauc_r = m.AUC_rlan(surv, self.event, self.time, self.predtimes)
        auc_r = np.asarray(auc_r, dtype=float).ravel()
        iauc_r = float(np.asarray(iauc_r, dtype=float))

        # ---- Python via AUC_python (returns {"auc": ...}) ----
        out_py = m.AUC_python(surv, self.event, self.time, self.predtimes)
        auc_py = np.asarray(out_py["auc"], dtype=float).ravel()
        iauc_py = float(m.get_integrated(auc_py, self.predtimes))

        # ---- compare ----
        self._assert_close_vec(auc_r, auc_py, atol=atol_auc, name="AUC")
        self._assert_close_scalar(iauc_r, iauc_py, atol=atol_iauc, name="iAUC")

    def test_auc_matrix(self):
        self._run_compare(self.surv_mat)

    def test_auc_vector(self):
        self._run_compare(self.surv_vec)


if __name__ == "__main__":
    unittest.main()
