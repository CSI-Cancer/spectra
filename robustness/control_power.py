"""How many more test controls are needed? Precision and power by simulation from the locked-model test scores.

Assumptions: the 44 current test controls represent the control population (smoothed bootstrap: resample observed control
log-odds scores and add Gaussian kernel noise, Silverman bandwidth); the 713 test cancers are fixed. New controls are scored by
the locked model and pooled with the existing 44. For each total number of controls N:
  * AUROC 95% CI width (stratified bootstrap within each simulated study);
  * specificity at the locked 90% cut-off: Wilson 95% CI half-width;
  * sensitivity at 90% / 95% specificity with the cut-off re-estimated from the controls: spread across simulated studies (2.5-97.5%);
  * power to show specificity > 85% (one-sided exact binomial, alpha 0.025) if true specificity equals the observed 90.9%.
"""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd
from scipy.stats import binom, norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'figures/code')); import sx  # noqa: E402
OUT = REPO / 'analyses/revision_20261117/control_power'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261117)
p = sx.primary_predictions(); ops = sx.operating_points()
lg = lambda x: np.log(np.clip(x, 1e-9, 1 - 1e-9) / (1 - np.clip(x, 1e-9, 1 - 1e-9)))
ca, co = lg(p.loc[p.label == 1, 'probability'].to_numpy()), lg(p.loc[p.label == 0, 'probability'].to_numpy())
T90 = lg(np.array(ops[.9]))
bw = 1.06 * co.std() * len(co) ** (-1 / 5)
true_spec90 = float((co < T90).mean())


def draw_controls(n):
    return np.clip(rng.choice(co, n) + rng.normal(0, bw, n), co.min(), co.max())  # smoothed, kept within the observed score range


def auc(pos, neg):
    allv = np.concatenate([pos, neg]); rk = pd.Series(allv).rank().to_numpy()
    return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def wilson_half(k, n, z=1.96):
    ph = k / n; d = 1 + z * z / n; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d; return h


rows = []
for N in [44, 75, 100, 150, 200, 300, 500]:
    widths, s90, s95 = [], [], []
    for sim in range(400):
        c = draw_controls(N)
        # AUROC CI width: bootstrap within this simulated study (200 reps)
        reps = [auc(ca[rng.integers(0, len(ca), len(ca))], c[rng.integers(0, N, N)]) for _ in range(200)] if sim < 100 else None
        if reps is not None: widths.append(np.percentile(reps, 97.5) - np.percentile(reps, 2.5))
        for spec, store in ((.9, s90), (.95, s95)):
            k = int(np.ceil(spec * N)); t = np.sort(c)[k - 1]; store.append((ca > t).mean())
    # specificity CI half-width at the locked cut-off, if true specificity = observed
    half = wilson_half(round(true_spec90 * N), N)
    # power: exact one-sided lower bound > 0.85
    pw = {}
    for lo_ in (.80, .85):
        kcrit = next(k for k in range(N + 1) if binom.sf(k - 1, N, lo_) <= .025)  # smallest k with P(X>=k | p=lo_) <= .025
        pw[lo_] = float(binom.sf(kcrit - 1, N, true_spec90))
    rows.append(dict(controls=N, new_controls_needed=N - 44, AUROC_CI_width=float(np.median(widths)),
                     spec90_CI_halfwidth=half, sens90_range_low=np.percentile(s90, 2.5), sens90_range_high=np.percentile(s90, 97.5),
                     sens95_range_low=np.percentile(s95, 2.5), sens95_range_high=np.percentile(s95, 97.5), power_spec_gt_80=pw[.80], power_spec_gt_85=pw[.85]))
r = pd.DataFrame(rows); r.to_csv(OUT / 'control_power.csv', index=False)
# controls needed for given specificity CI half-widths at true spec 0.909 / 0.95 / 0.99
need = {}
for ps in (.909, .95, .99):
    for hw in (.05, .03, .02, .01):
        n = next(n for n in range(20, 20001) if wilson_half(round(ps * n), n) <= hw); need[f'spec{ps}_halfwidth{hw}'] = n
json.dump(dict(observed_spec90=true_spec90, bandwidth=bw, controls_for_spec_halfwidth=need), open(OUT / 'summary.json', 'w'), indent=1)
pd.set_option('display.width', 200); print(r.round(3).to_string(index=False)); print(json.dumps(need, indent=1))
