"""Cancer-type-balanced (macro) decomposition of the cancer-control gap: each of the 8 cancer types with >=10 test cases
weighted equally (as macro8 AUROC), against the common 44 controls. Stratified bootstrap within type and controls, B=4000.
Also per-type cluster share CIs. Cancer types are the audited reporting types used in the paper. Aggregate outputs only."""
import numpy as np
import pandas as pd
from shap_common import ATTR, OUT, REPO, RUN

donors = pd.read_csv(ATTR / 'donors.csv', dtype={'donor_id': str}).set_index('donor_id')
phi = pd.concat([pd.read_parquet(RUN / 'donors' / f'{d}.parquet') for d in donors.index])
P = phi.pivot_table(index='donor_id', columns='cluster', values='phi', aggfunc='mean', fill_value=0.).reindex(donors.index).fillna(0.)
lab = donors.label
# audited reporting cancer types, as in the paper's per-type tables (LMD -> Breast; LPL split from myeloma)
rep = pd.read_csv(REPO / 'analyses/cancer_type_audit_20261130/reporting_cancer_type_private.csv', dtype={'donor_id': str}).set_index('donor_id').reporting_cancer_type
ct = donors.cancer_types.copy(); m = ct.ne('Control') & ct.index.isin(rep.index); ct[m] = rep.reindex(ct.index[m]).to_numpy()
assert not ct.eq('Leptomeningeal Disease (LMD)').any()
types = [t for t, n in ct[lab == 1].value_counts().items() if n >= 10]
cols = list(P.columns); C = P[lab == 0].to_numpy(); A = {t: P[(lab == 1) & (ct == t)].to_numpy() for t in types}
rng = np.random.default_rng(20261111); B = 4000
macro = np.empty((B, len(cols))); per = {t: np.empty((B, len(cols))) for t in types}
for b in range(B):
    c = C[rng.integers(0, len(C), len(C))].mean(0)
    gs = []
    for t in types:
        g = A[t][rng.integers(0, len(A[t]), len(A[t]))].mean(0) - c; per[t][b] = g / g.sum(); gs.append(g)
    m = np.mean(gs, 0); macro[b] = m / m.sum()
point = np.mean([A[t].mean(0) - C.mean(0) for t in types], 0)
M = pd.DataFrame(dict(cluster=cols, share=point / point.sum(), lo=np.quantile(macro, .025, 0), hi=np.quantile(macro, .975, 0))).sort_values('share', ascending=False)
M.to_csv(OUT / 'gap_by_population_macro8.csv', index=False)
rows = []
for t in types:
    g = A[t].mean(0) - C.mean(0)
    for k, c in enumerate(cols):
        rows.append(dict(cancer_type=t, n=len(A[t]), cluster=c, share=g[k] / g.sum(), lo=np.quantile(per[t][:, k], .025), hi=np.quantile(per[t][:, k], .975)))
pd.DataFrame(rows).to_csv(OUT / 'gap_share_per_cancer_type_ci.csv', index=False)
print(M.head(8).round(3).to_string(index=False))
R = pd.DataFrame(rows); print(R[R.cluster.isin([10, 18, 15])].pivot(index='cancer_type', columns='cluster', values='share').round(2))
print(R[R.cluster == 10].round(3).to_string(index=False))
