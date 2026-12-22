"""Aggregate run_joint.py (clusters 5, 10, 15, 18 removed together, or kept alone) with the shared-control stratified
bootstrap (pkg_common.Boot, same 4,000 replicates as every other CI). Ensemble probability = 3-seed mean; matched random =
mean probability over the 5 draws. Output (aggregate): analyses/cancer_specific_dependencies_20261203/joint4_auroc.csv,
joint4_summary.json."""
import json
import numpy as np
import pandas as pd
from scipy.special import logit
from pkg_common import OUT, REPO, Boot, cohort

RUN = REPO / 'runs/joint_population_removal_20261203'
d = cohort(); ids = d.index; bt = Boot(d)
L = pd.concat([pd.read_parquet(RUN / 'donors' / f'{i}.parquet') for i in ids])
base = L[L.condition == 'base'].set_index('donor_id').prob.reindex(ids); b0 = base.to_numpy()
assert np.allclose(b0, d.probability, atol=1e-5)
tg = L[L.kind == 'targeted'].pivot_table(index='donor_id', columns='condition', values='prob').reindex(ids)
rd = L[L.kind == 'random'].groupby(['donor_id', 'condition']).prob.mean().unstack().reindex(ids)
frac = (L[(L.kind == 'targeted') & (L.condition == 'remove_joint4')].set_index('donor_id').eval('n_cells_changed / n_cells')).reindex(ids)
rows, summ = [], dict(patients_without_any=int(frac.isna().sum()), median_fraction_removed=float(frac.median()),
                      fraction_removed_iqr=[float(frac.quantile(.25)), float(frac.quantile(.75))])
lb = logit(np.clip(b0, 1e-7, 1 - 1e-7)); ca = d.label.to_numpy() == 1
for c in ['remove_joint4', 'keep_joint4']:
    t = tg[c].fillna(base).to_numpy(); r = rd[c].fillna(base).to_numpy()
    A, R, Dt, Dtr = bt.ci(t), bt.ci(r), bt.ci(t, b0), bt.ci(t, r)
    for k in A:
        rows.append(dict(condition=c, metric=k, auroc=A[k][0], lo=A[k][1], hi=A[k][2], random_auroc=R[k][0],
                         delta_vs_intact=Dt[k][0], delta_lo=Dt[k][1], delta_hi=Dt[k][2],
                         targeted_minus_random=Dtr[k][0], tmr_lo=Dtr[k][1], tmr_hi=Dtr[k][2]))
    dt = logit(np.clip(t, 1e-7, 1 - 1e-7)) - lb; dr = logit(np.clip(r, 1e-7, 1 - 1e-7)) - lb
    summ[c] = dict(median_dlogodds_cancers=float(np.median(dt[ca])), median_dlogodds_controls=float(np.median(dt[~ca])),
                   median_dlogodds_cancers_random=float(np.median(dr[ca])), median_dlogodds_controls_random=float(np.median(dr[~ca])))
T = pd.DataFrame(rows); T.to_csv(OUT / 'joint4_auroc.csv', index=False)
json.dump(dict(note=__doc__, **summ), open(OUT / 'joint4_summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
print(T.round(3).to_string(index=False))
