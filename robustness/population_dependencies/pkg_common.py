"""Shared helpers for these analyses: test cohort with audited reporting types, and a stratified patient bootstrap
whose replicates are reused across every condition (paired comparisons). Controls (44) are resampled once per replicate
and shared by all cancer types; each cancer type is resampled within itself (same scheme as
analyses/bootstrap_ci_20261111). Macro AUROC = mean over the eight types with >=10 test cases, recomputed per replicate."""
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ATTR = REPO / 'runs/figure3_locked6_attribution_20261111'
OUT = REPO / 'analyses/cancer_specific_dependencies_20261203'
B, BOOT_SEED = 4000, 20261111


def cohort():
    d = pd.read_csv(ATTR / 'donors.csv', dtype={'donor_id': str}, float_precision='round_trip')
    r = pd.read_csv(REPO / 'analyses/cancer_type_audit_20261130/reporting_cancer_type_private.csv', dtype={'donor_id': str}).set_index('donor_id')
    d['type'] = d.cancer_types
    m = d.label.eq(1) & d.donor_id.isin(r.index)
    d.loc[m, 'type'] = d.loc[m, 'donor_id'].map(r.reporting_cancer_type)
    d['mm_state'] = d.donor_id.map(r.mm_state)
    d.loc[d.label.eq(0), 'type'] = 'Control'
    assert not d.type.eq('Leptomeningeal Disease (LMD)').any() and d.label.eq(0).sum() == 44 and len(d) == 757
    return d.set_index('donor_id')


def macro_types(d):
    n = d[d.label == 1].type.value_counts()
    return sorted(n[n >= 10].index)


def auc(pos, neg):
    """Mann-Whitney AUROC with ties = 0.5 (exact; sorted search over the negatives)."""
    pos = np.asarray(pos, float); neg = np.sort(np.asarray(neg, float))
    lt = np.searchsorted(neg, pos, 'left'); le = np.searchsorted(neg, pos, 'right')
    return float((lt + .5 * (le - lt)).sum() / (len(pos) * len(neg)))


class Boot:
    """Index replicates: controls once per replicate; each type resampled within itself; pooled = union of types."""

    def __init__(self, d, b=B, seed=BOOT_SEED):
        rng = np.random.default_rng(seed)
        self.d = d; self.types = macro_types(d)
        self.ctrl = np.flatnonzero(d.label.values == 0)
        self.case_by_type = {t: np.flatnonzero((d.label.values == 1) & (d.type.values == t)) for t in sorted(d[d.label == 1].type.unique())}
        self.rep = []
        for _ in range(b):
            c = rng.choice(self.ctrl, len(self.ctrl))
            per = {t: rng.choice(ix, len(ix)) for t, ix in self.case_by_type.items()}
            self.rep.append((c, per))

    def metrics(self, s, c_idx=None, per=None):
        """Pooled, macro and per-type AUROC of score vector s (aligned to d) for one index set (default: observed)."""
        c_idx = self.ctrl if c_idx is None else c_idx; per = self.case_by_type if per is None else per
        neg = s[c_idx]; out = {t: auc(s[per[t]], neg) for t in self.types}
        out['pooled'] = auc(s[np.concatenate(list(per.values()))], neg)
        out['macro'] = float(np.mean([out[t] for t in self.types]))
        return out

    def ci(self, s, s_ref=None):
        """Observed metrics and percentile 95% CIs for s, or for the paired difference s - s_ref on the same replicates."""
        obs = self.metrics(s); ref = self.metrics(s_ref) if s_ref is not None else None
        keys = list(obs)
        rows = []
        for c, p in self.rep:
            a = self.metrics(s, c, p); r_ = self.metrics(s_ref, c, p) if s_ref is not None else None
            rows.append([a[k] - (r_[k] if r_ else 0) for k in keys])
        reps = np.array(rows)
        est = {k: obs[k] - (ref[k] if ref else 0) for k in keys}
        return {k: (est[k], float(np.quantile(reps[:, j], .025)), float(np.quantile(reps[:, j], .975))) for j, k in enumerate(keys)}
