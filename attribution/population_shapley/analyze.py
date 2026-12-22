"""Stage 3: exact decomposition of the cancer-control gap by cell population from population Shapley values (CPU).

Run only after select_cell_method.py select has written runs/.../selection.json (asserted).
phi_bar[patient, cluster] = mean over seeds of Shapley phi (logit); absent populations contribute 0.
Seed-mean logit = mean_s v_empty_s + sum_k phi_bar_k, so the cancer-control gap = sum_k gap_k exactly (v_empty is patient-independent).
Bootstrap: stratified patient bootstrap, cancers and controls resampled separately, B=4000, seed 20261111 (as analyses/bootstrap_ci_20261111).
Aggregate outputs only (no donor IDs) in analyses/population_shapley_20261202.
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from shap_common import ATTR, LEIDEN, OUT, REPO, RUN, SEEDS, read, utc, write

assert (RUN / 'selection.json').exists(), 'Stage 2 selection must be recorded first'
OUT.mkdir(parents=True, exist_ok=True)
donors = pd.read_csv(ATTR / 'donors.csv', dtype={'donor_id': str}).set_index('donor_id')
phi = pd.concat([pd.read_parquet(RUN / 'donors' / f'{d}.parquet') for d in donors.index])
assert phi.donor_id.nunique() == 757
num = pd.read_csv(LEIDEN / 'cluster_display_numbers.csv').set_index('cluster').number
names = pd.read_csv(LEIDEN / 'cluster_names.csv').set_index('cluster').name
name_of = {int(num[c]): names[c] for c in names.index}
table = pd.read_csv(LEIDEN / 'cluster_table.csv').set_index('cluster'); table.index = [int(num[c]) for c in table.index]
lab = donors.label

# ---- integrity
per = phi.groupby(['donor_id', 'seed']).agg(s=('phi', 'sum'), vf=('v_full', 'first'), ve=('v_empty', 'first'), n_perm=('n_perm', 'first'),
                                            maxse=('se', 'max'))
eff = (per.s - (per.vf - per.ve)).abs().max()
assert eff < 1e-6, eff
assert per.groupby('seed').ve.nunique().eq(1).all()
seed_logit = per.vf.unstack('seed').reindex(lab.index)
saved = {s: pd.read_csv(REPO / f'runs/reference_control_test_20261110_v1a/private_seed_{s}_group_predictions.csv', dtype={'donor_id': str})
         .query('primary_evaluation').set_index('donor_id').logit.reindex(lab.index) for s in SEEDS}
replay = max(float((seed_logit[s] - saved[s]).abs().max()) for s in SEEDS)
P = phi.pivot_table(index='donor_id', columns='cluster', values='phi', aggfunc='mean', fill_value=0.).reindex(lab.index).fillna(0.)
# pivot mean over seeds treats a seed-missing row as absent; clusters are present for all seeds of a patient, so this is the seed mean
cnt = phi.groupby(['donor_id', 'cluster']).seed.nunique(); assert (cnt == 3).all()
SE = phi.assign(v=phi.se ** 2).groupby(['donor_id', 'cluster']).v.sum().pipe(lambda v: np.sqrt(v) / 3)  # SE of the seed mean
mean_logit = seed_logit.mean(axis=1)
recon = P.sum(axis=1) + per.ve.groupby('seed').first().mean()
integrity = dict(patients=757, efficiency_max_abs_error=float(eff), replay_vs_saved_bf16_max=replay,
                 recon_max_abs_error=float((recon - mean_logit).abs().max()),
                 auroc_seed_mean_logit=float(roc_auc_score(lab, mean_logit)),
                 n_perm=dict(per.n_perm.describe().round(1)), patient_cluster_se_seed_mean=dict(SE.describe().round(3)),
                 v_empty={str(s): float(per.ve.xs(s, level='seed').iloc[0]) for s in SEEDS})

# ---- gap decomposition
ca, co = np.flatnonzero(lab.values == 1), np.flatnonzero(lab.values == 0)
X = P.to_numpy()
gap = X[ca].mean(0) - X[co].mean(0); total = gap.sum()
rng = np.random.default_rng(20261111); B = 4000; boot = np.empty((B, X.shape[1])); bt = np.empty(B)
for b in range(B):
    i = rng.choice(ca, len(ca)); j = rng.choice(co, len(co)); boot[b] = X[i].mean(0) - X[j].mean(0); bt[b] = boot[b].sum()
share_boot = boot / bt[:, None]
rows = []
for k, c in enumerate(P.columns):
    present = (phi[phi.cluster == c].groupby('donor_id').size() > 0).reindex(lab.index).fillna(False)
    rows.append(dict(cluster=int(c), name=name_of[int(c)], gap=gap[k], gap_lo=np.quantile(boot[:, k], .025), gap_hi=np.quantile(boot[:, k], .975),
                     share_of_gap=gap[k] / total, share_lo=np.quantile(share_boot[:, k], .025), share_hi=np.quantile(share_boot[:, k], .975),
                     mean_phi_cancer=X[ca, k].mean(), mean_phi_control=X[co, k].mean(), mean_phi_all=X[:, k].mean(),
                     auroc_phi=roc_auc_score(lab, X[:, k]), patients_present_cancer=float(present[lab == 1].mean()),
                     patients_present_control=float(present[lab == 0].mean()),
                     fig3b_relevance_share=table.relevance_share.get(int(c)), fig3b_emphasis_log2_cancer=table.emphasis_log2_cancer.get(int(c)),
                     fig3b_emphasis_log2_control=table.emphasis_log2_control.get(int(c)), abundance_auc=table.abundance_auc.get(int(c))))
G = pd.DataFrame(rows).sort_values('gap', ascending=False)
G.to_csv(OUT / 'gap_by_population.csv', index=False)
gap_summary = dict(total_gap=float(total), total_gap_ci=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))])

# ---- per seed
ps = []
for s in SEEDS:
    Ps = phi[phi.seed == s].pivot_table(index='donor_id', columns='cluster', values='phi', fill_value=0.).reindex(lab.index).fillna(0.)
    g = Ps[lab == 1].mean() - Ps[lab == 0].mean()
    for c, v in g.items():
        ps.append(dict(seed=s, cluster=int(c), gap=v, share_of_gap=v / g.sum()))
PS = pd.DataFrame(ps); PS.to_csv(OUT / 'gap_by_population_per_seed.csv', index=False)

# ---- per cancer type (>=10 cases) against the common 44 controls
ct = []
for t, idx in donors[donors.label == 1].groupby('cancer_types').groups.items():
    if len(idx) < 10:
        continue
    g = P.loc[idx].mean() - P[lab == 0].mean()
    for c, v in g.items():
        ct.append(dict(cancer_type=t, n=len(idx), cluster=int(c), gap=v, share_of_gap=v / g.sum()))
pd.DataFrame(ct).to_csv(OUT / 'gap_by_population_per_cancer_type.csv', index=False)

# ---- emphasis vs predictive contribution
E = G[['cluster', 'name', 'mean_phi_all', 'gap', 'fig3b_relevance_share', 'fig3b_emphasis_log2_cancer', 'abundance_auc']].copy()
E.to_csv(OUT / 'emphasis_vs_contribution.csv', index=False)
rel = dict(spearman_meanphi_vs_gap=spearmanr(E.mean_phi_all, E.gap).correlation,
           spearman_fig3b_share_vs_gap=spearmanr(E.fig3b_relevance_share, E.gap).correlation,
           spearman_fig3b_share_vs_meanphi=spearmanr(E.fig3b_relevance_share, E.mean_phi_all).correlation)

# ---- AttnLRP gap decomposition (incomplete) vs Shapley
old = pd.read_csv(REPO / 'analyses/ablation_coherence_20261202/gap_by_cluster.csv')
old = old[old.cl != 'unallocated'].assign(cluster=lambda d: d.cl.astype(int)).set_index('cluster').gap
cmp_lrp = dict(spearman_gap_attnlrp_vs_shapley=spearmanr(old.reindex(G.cluster), G.gap).correlation,
               attnlrp_unallocated_share=0.620)

# ---- agreement with whole-cluster removal (ensemble probability -> logit; full-coalition marginal vs Shapley average)
R = pd.read_csv(REPO / 'runs/revision_20261117/cluster_removal/cluster_removal_per_patient_private.csv', dtype={'donor_id': str}).set_index('donor_id')
L = lambda v: logit(np.clip(v, 1e-7, 1 - 1e-7))
abl = []
for c in (10, 20, 21):
    drop = (L(R.base) - L(R[f'cluster{c}_removed'])).reindex(lab.index)
    has = R[f'cluster{c}_n'].reindex(lab.index) > 0
    abl.append(dict(cluster=c, spearman_patient=spearmanr(drop[has], P.loc[has, c]).correlation,
                    removal_drop_cancer=float(drop[has & (lab == 1)].mean()), removal_drop_control=float(drop[has & (lab == 0)].mean()),
                    shapley_phi_cancer=float(P.loc[has & (lab == 1), c].mean()), shapley_phi_control=float(P.loc[has & (lab == 0), c].mean())))
pd.DataFrame(abl).to_csv(OUT / 'shapley_vs_cluster_removal.csv', index=False)

rec = dict(created_utc=utc(), integrity=integrity, gap=gap_summary, emphasis_relations=rel, attnlrp_comparison=cmp_lrp,
           selection=read(RUN / 'selection.json'), precision=read(RUN / 'precision_decision.json'),
           note='Exploratory, post hoc, test cohort (713 cancers / 44 controls). Removal game; empty coalition = summary token only.')
write(OUT / 'summary.json', rec)
print(pd.Series(integrity).to_string()); print(gap_summary, rel, cmp_lrp)
print(G[['cluster', 'name', 'gap', 'gap_lo', 'gap_hi', 'share_of_gap', 'mean_phi_cancer', 'mean_phi_control', 'auroc_phi', 'fig3b_relevance_share']].round(3).to_string(index=False))
print(pd.DataFrame(abl).round(3).to_string(index=False))
print(PS.pivot(index='cluster', columns='seed', values='share_of_gap').round(2).loc[G.cluster].to_string())
