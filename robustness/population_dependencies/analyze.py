"""Analysis (CPU) of run.py outputs: cancer-specific cellular dependencies.

For every condition (remove one of 23 clusters; keep only top-10/50/100 or mass-90 cells), with the ensemble probability
(3-seed mean, the paper's endpoint) and the matched random counterpart (mean probability over 5 draws):
  ablation_auroc.csv      pooled, macro and per-type AUROC; change vs intact (paired) and targeted minus random (paired),
                          95% CIs from the shared-control stratified bootstrap (pkg_common.Boot, same replicates throughout)
  ablation_logodds.csv    median change in ensemble log-odds per group (each cancer type, controls), targeted and random
  attribution_vs_ablation.csv  per cancer type, Spearman correlation across the 23 populations between the population
                          Shapley share of that type's cancer-control difference and the loss of that type's AUROC on
                          removing the population (targeted minus random); and pooled over types
Patients lacking a cluster keep their intact score for that condition. Exploratory, post hoc, test cohort."""
import json
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from pkg_common import OUT, REPO, Boot, cohort

RUN = REPO / 'runs/cancer_specific_dependencies_20261203'
d = cohort(); ids = d.index
L = pd.concat([pd.read_parquet(RUN / 'donors' / f'{i}.parquet') for i in ids])
assert L.donor_id.nunique() == 757
base = L[L.condition == 'base'].set_index('donor_id').prob.reindex(ids)
assert np.allclose(base, d.probability, atol=1e-5)
tg = L[L.kind == 'targeted'].pivot_table(index='donor_id', columns='condition', values='prob').reindex(ids)
rd = L[L.kind == 'random'].groupby(['donor_id', 'condition']).prob.mean().unstack().reindex(ids)
nchg = L[L.kind == 'targeted'].pivot_table(index='donor_id', columns='condition', values='n_cells_changed').reindex(ids)
conds = [f'remove_cl{k}' for k in range(1, 24)] + ['keep_top10', 'keep_top50', 'keep_top100', 'keep_mass90']
for c in conds:
    tg[c] = tg[c].fillna(base); rd[c] = rd[c].fillna(base)
bt = Boot(d); b0 = base.to_numpy()
rows = []
for c in conds:
    t, r = tg[c].to_numpy(), rd[c].to_numpy()
    A, Dt, Dr, Dtr = bt.ci(t), bt.ci(t, b0), bt.ci(r, b0), bt.ci(t, r)
    for k in A:
        rows.append(dict(condition=c, metric=k, auroc=A[k][0], delta_vs_intact=Dt[k][0], delta_lo=Dt[k][1], delta_hi=Dt[k][2],
                         random_delta_vs_intact=Dr[k][0], targeted_minus_random=Dtr[k][0], tmr_lo=Dtr[k][1], tmr_hi=Dtr[k][2]))
    print(c, {k: round(A[k][0], 3) for k in ('pooled', 'macro')}, 'tmr macro', round(Dtr['macro'][0], 3), flush=True)
AB = pd.DataFrame(rows); AB.to_csv(OUT / 'ablation_auroc.csv', index=False)

lo = []
lb = logit(np.clip(b0, 1e-7, 1 - 1e-7))
grp = d.type.where(d.label == 1, 'Control')
for c in conds:
    dt = logit(np.clip(tg[c].to_numpy(), 1e-7, 1 - 1e-7)) - lb; dr = logit(np.clip(rd[c].to_numpy(), 1e-7, 1 - 1e-7)) - lb
    has = nchg[c].fillna(0).to_numpy() > 0 if c.startswith('remove') else np.ones(len(ids), bool)
    for g in ['all cancers'] + bt.types + ['Control']:
        m = (d.label.to_numpy() == 1) if g == 'all cancers' else (grp.to_numpy() == g)
        m = m & has
        lo.append(dict(condition=c, group=g, patients=int(m.sum()), median_dlogodds=float(np.median(dt[m])) if m.any() else np.nan,
                       median_dlogodds_random=float(np.median(dr[m])) if m.any() else np.nan))
pd.DataFrame(lo).to_csv(OUT / 'ablation_logodds.csv', index=False)

sh = pd.read_csv(REPO / 'analyses/population_shapley_20261202/gap_share_per_cancer_type_ci.csv')
av = []; pts = []
for t in bt.types:
    s = sh[sh.cancer_type == t].set_index('cluster').share
    loss = -AB[(AB.metric == t) & AB.condition.str.startswith('remove_cl')].assign(cluster=lambda x: x.condition.str[9:].astype(int)).set_index('cluster').targeted_minus_random
    j = s.index.intersection(loss.index); rho = spearmanr(s[j], loss[j])
    av.append(dict(cancer_type=t, spearman=rho.correlation, p=rho.pvalue, populations=len(j)))
    pts += [dict(cancer_type=t, cluster=int(k), shapley_share=float(s[k]), auroc_loss_vs_random=float(loss[k])) for k in j]
P = pd.DataFrame(pts); rho = spearmanr(P.shapley_share, P.auroc_loss_vs_random)
av.append(dict(cancer_type='all types pooled', spearman=rho.correlation, p=rho.pvalue, populations=len(P)))
pd.DataFrame(av).to_csv(OUT / 'attribution_vs_ablation.csv', index=False); P.to_csv(OUT / 'attribution_vs_ablation_points.csv', index=False)
json.dump(dict(note=__doc__, patients=757, macro_types=bt.types, draws=5, bootstrap=dict(B=len(bt.rep), seed=20261111),
               max_base_batch_noise_logit=float(L.base_batch_noise_logit.max())), open(OUT / 'ablation_summary.json', 'w'), indent=1)
print(pd.DataFrame(av).round(3).to_string(index=False))
H = AB[AB.condition.str.startswith('remove_cl')].pivot(index='condition', columns='metric', values='targeted_minus_random')
print(H.reindex([f'remove_cl{k}' for k in range(1, 24)]).round(3).to_string())
print(AB[AB.condition.str.startswith('keep') & AB.metric.isin(['pooled', 'macro'])].round(3).to_string(index=False))
