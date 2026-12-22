"""Patient-level bootstrap CI for the attribution-ablation correlation.

The point estimate (Spearman rho across 23 populations x 8 cancer types = 184 pairs, between a population's Shapley share of
the cancer-control difference in a type and the change in that type's AUROC when the population is removed, relative to
matched random removal) treats the 184 pairs as independent, although they share patients and the 44 controls. Here both
quantities are recomputed on every replicate of the shared-control stratified patient bootstrap (pkg_common.Boot, the same
4,000 replicates as all other CIs; controls resampled once per replicate and shared by all types, cases within type), and
rho is recomputed per replicate. Also per-type rho (23 points each). Aggregate output only:
analyses/cancer_specific_dependencies_20261203/attribution_vs_ablation_bootstrap.csv"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pkg_common import OUT, REPO, Boot, auc, cohort

RUN = REPO / 'runs/cancer_specific_dependencies_20261203'
SH = REPO / 'runs/population_shapley_20261202/donors'
d = cohort(); ids = d.index; bt = Boot(d)
L = pd.concat([pd.read_parquet(RUN / 'donors' / f'{i}.parquet') for i in ids])
base = L[L.condition == 'base'].set_index('donor_id').prob.reindex(ids)
tg = L[L.kind == 'targeted'].pivot_table(index='donor_id', columns='condition', values='prob').reindex(ids)
rd = L[L.kind == 'random'].groupby(['donor_id', 'condition']).prob.mean().unstack().reindex(ids)
clusters = list(range(1, 24))
T = np.column_stack([tg[f'remove_cl{k}'].fillna(base).to_numpy() for k in clusters])   # patients x clusters
R_ = np.column_stack([rd[f'remove_cl{k}'].fillna(base).to_numpy() for k in clusters])
phi = pd.concat([pd.read_parquet(SH / f'{i}.parquet') for i in ids])
P = phi.pivot_table(index='donor_id', columns='cluster', values='phi', aggfunc='mean', fill_value=0.).reindex(ids).fillna(0.)
P = P.reindex(columns=clusters, fill_value=0.).to_numpy()
types = bt.types


def stats(c_idx, per):
    """Per type: Shapley share of the cancer-control gap and AUROC change (targeted minus random) for each cluster."""
    cm = P[c_idx].mean(0); share, dauc = {}, {}
    for t in types:
        g = P[per[t]].mean(0) - cm; share[t] = g / g.sum()
        dauc[t] = np.array([auc(T[per[t], k], T[c_idx, k]) - auc(R_[per[t], k], R_[c_idx, k]) for k in range(len(clusters))])
    return share, dauc


def rhos(share, dauc):
    x = np.concatenate([share[t] for t in types]); y = np.concatenate([dauc[t] for t in types])
    out = {'all types pooled': spearmanr(x, y).correlation}
    for t in types:
        out[t] = spearmanr(share[t], dauc[t]).correlation
    return out


obs = rhos(*stats(bt.ctrl, bt.case_by_type))
reps = []
for b, (c, per) in enumerate(bt.rep):
    reps.append(rhos(*stats(c, per)))
    if b % 500 == 0:
        print(b, round(reps[-1]['all types pooled'], 3), flush=True)
R = pd.DataFrame(reps)
rows = [dict(scope=k, spearman=obs[k], lo=float(np.quantile(R[k], .025)), hi=float(np.quantile(R[k], .975)),
             frac_replicates_below_zero=float((R[k] < 0).mean()), points=184 if k == 'all types pooled' else 23) for k in obs]
out = pd.DataFrame(rows); out.to_csv(OUT / 'attribution_vs_ablation_bootstrap.csv', index=False)
json.dump(dict(note=__doc__, B=len(bt.rep), seed=20261111), open(OUT / 'attribution_vs_ablation_bootstrap.json', 'w'), indent=1)
print(out.round(3).to_string(index=False))
