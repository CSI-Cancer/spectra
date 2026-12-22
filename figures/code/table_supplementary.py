"""Supplementary Tables 3 and 5-9 (composition baselines, cell and population removal, population shares by study, molecular profiling by cluster, within-cluster sample sizes). Writes CSV and Markdown (with caption) to final_figures/."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
import sx

OUT = sx.ROOT / 'final_figures'
A = sx.REPO / 'analyses/cancer_specific_dependencies_20261203'
sys.path.insert(0, str(sx.REPO / 'robustness/population_dependencies'))
from pkg_common import Boot, cohort  # noqa: E402

f2 = lambda x: '–' if pd.isna(x) else f'{x:.2f}'
ci = lambda e, l, h: f'{e:.2f} ({l:.2f}–{h:.2f})'
sci = lambda e, l, h: f'{e:+.3f} ({l:+.3f} to {h:+.3f})'
sg = lambda x: f'{0. if abs(x) < .005 else x:+.2f}'   # signed, no negative zero


def write(df, name, caption):
    df.to_csv(OUT / f'{name}.csv', index=False)
    md = [caption, '', '| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    md += ['| ' + ' | '.join(map(str, r)) + ' |' for r in df.itertuples(index=False)]
    (OUT / f'{name}.md').write_text('\n'.join(md) + '\n')


def table3_amend():
    t = pd.read_csv(OUT / 'SupplementaryTable5_cell_removal.csv')
    t = t.drop(columns=[c for c in ['Macro AUROC, 8 types (95% CI)', 'Median log-odds change, cancers (random)', 'Median log-odds change, controls (random)'] if c in t])   # idempotent
    d = cohort(); bt = Boot(d)
    M = pd.read_csv(sx.REPO / 'analyses/bluev2_ctc_distance_20261123/ablation/removal_per_patient_merged_private.csv', dtype={'donor_id': str}).set_index('donor_id').reindex(d.index)
    C = pd.read_csv(sx.REPO / 'runs/revision_20261117/cluster_removal/cluster_removal_per_patient_private.csv', dtype={'donor_id': str}).set_index('donor_id').reindex(d.index)
    assert np.allclose(M.base, d.probability, atol=1e-6) and np.allclose(C.base, d.probability, atol=1e-6)
    src = {'None (intact model)': (M, None), 'CK-gated cells': (M, 'CK_gate'), 'All CTC-like cells': (M, 'CTC_like'), 'Top-10 attributed cells': (M, 'top10'),
           'Top-50 attributed cells': (M, 'top50'), 'Mass-90 attributed cells': (M, 'mass90'), 'All cluster 10 cells': (C, 'cluster10'),
           'All cluster 20 cells': (C, 'cluster20'), 'All cluster 21 cells': (C, 'cluster21')}
    L = lambda v: logit(np.clip(np.asarray(v, float), 1e-7, 1 - 1e-7))
    lb = L(d.probability); ca = d.label.to_numpy() == 1
    mac, lo_ca, lo_co = [], [], []
    for r in t['Cells removed']:
        df, c = src[r]
        s = d.probability.to_numpy() if c is None else df[f'{c}_removed'].to_numpy()
        m = bt.ci(s)['macro']; mac.append(ci(*m))
        if c is None:
            lo_ca.append('–'); lo_co.append('–'); continue
        dt, dr = L(df[f'{c}_removed']) - lb, L(df[f'{c}_random']) - lb
        lo_ca.append(f'{sg(np.median(dt[ca]))} ({sg(np.median(dr[ca]))})'); lo_co.append(f'{sg(np.median(dt[~ca]))} ({sg(np.median(dr[~ca]))})')
    t.insert(3, 'Macro AUROC, 8 types (95% CI)', mac)
    t['Median log-odds change, cancers (random)'] = lo_ca; t['Median log-odds change, controls (random)'] = lo_co
    cap = ('**Supplementary Table 5 | In silico cell removal on the locked model.** Each cell set was removed from every held-out test patient '
           '(713 cancers, 44 controls; cancers and controls alike) and the locked three-model ensemble re-scored; matched random removal deletes '
           "the same number of the patient's other cells (mean of five draws). AUROC 95% CIs and differences from stratified patient bootstrap "
           '(4,000 replicates; cancer patients resampled within cancer type and the 44 controls once per replicate). Macro AUROC averages the '
           'eight cancer types with at least ten test patients. Sensitivity is given at the original cut-off (with the number of controls below it) '
           'and at a cut-off re-estimated on the altered control scores to keep 40 of 44 controls below. The last two columns give the median '
           'change in ensemble log-odds after targeted removal, with matched random removal in parentheses. Removal alters the input distribution, '
           'so these results show what the model output depends on, not the causal role of the removed cells.')
    write(t, 'SupplementaryTable5_cell_removal', cap)
    return t


def table6():
    imc = pd.read_csv(A / 'imc_by_cluster.csv'); seq = pd.read_csv(A / 'sequencing_by_cluster.csv'); w = pd.read_csv(A / 'within_cluster_sample_sizes.csv')
    rows = []
    M5 = ['EpCAM', 'CD44', 'CD31', 'CD14', 'CD68', 'CD66b', 'CD3', 'CD45RA', 'CD61']   # Fig. 5a order
    I5 = pd.read_csv(A.parents[0] / 'cnv_attribution_20261112/figure_data/imc_cells.csv')
    for c in [20, 21, 17, 10, 16]:
        r = dict(Cluster=c)
        i = imc[imc.cluster == c]
        if len(i):
            i = i.iloc[0]
            r['IMC cells (patients; controls)'] = f'{i.cells} ({i.patients}; {i.control_patients})'
            r['IMC, most cells from one patient'] = int(i.max_cells_one_patient)
            g5 = I5[I5.cluster == c]   # all Fig. 5a markers, positive / measured
            r['IMC markers positive / measured'] = '; '.join(f'{m} {int((g5[m] == 1).sum())}/{int(g5[m].notna().sum())}' for m in M5 if g5[m].notna().sum())
        else:
            r['IMC cells (patients; controls)'] = '–'; r['IMC, most cells from one patient'] = '–'; r['IMC markers positive / measured'] = '–'
        s = seq[seq.cluster == c].iloc[0]
        r['Sequenced cells (patients)'] = f'{s.cells} ({s.patients})'
        r['Copy-number-altered cells'] = f'{s.altered_cells} ({s.altered_pct:.0f}%)'
        r['Patients with ≥1 altered cell'] = int(s.patients_with_altered_cell)
        r['Altered %, leaving out one patient'] = f'{s.loo_altered_pct_min:.0f}–{s.loo_altered_pct_max:.0f}%'
        rows.append(r)
    # clusters 5, 15, 18: cells passing all model-input filters regardless of attribution, training and test patients,
    # same blood tube (validation/clusters_5_15_18/fig5_data_ext.py); CD61 added to the IMC markers
    X = A.parents[0] / 'molecular_clusters_5_15_18_20261222/figure5_ext'
    xi = pd.read_csv(X / 'imc_cells_ext.csv'); xs = pd.read_csv(X / 'sequenced_cells_ext.csv')
    for c in [5, 15, 18]:
        g = xi[xi.cluster == c]; sq = xs[xs.cluster == c]; alt = sq.altered.astype(bool)
        mk = [(m, int((g[m] == 1).sum()), int(g[m].notna().sum())) for m in M5]
        loo = [alt[sq.patient_index != p_].mean() * 100 for p_ in sq.patient_index.unique()]
        rows.append({'Cluster': c, 'IMC cells (patients; controls)': f'{len(g)} ({g.patient_index.nunique()}; {g[g.control.astype(bool)].patient_index.nunique()})',
                     'IMC, most cells from one patient': int(g.patient_index.value_counts().max()),
                     'IMC markers positive / measured': '; '.join(f'{m} {k}/{n}' for m, k, n in mk if n),
                     'Sequenced cells (patients)': f'{len(sq)} ({sq.patient_index.nunique()})',
                     'Copy-number-altered cells': f'{int(alt.sum())} ({alt.mean() * 100:.0f}%)',
                     'Patients with ≥1 altered cell': int(sq[alt].patient_index.nunique()),
                     'Altered %, leaving out one patient': f'{min(loo):.0f}–{max(loo):.0f}%'})
    mol = pd.DataFrame(rows)
    cap = ('**Supplementary Table 8 | Patient representation in molecular profiling and within-cluster analyses.** a, High-attribution test and '
           'training cells profiled by imaging mass cytometry (IMC; usable acquisitions, nucleus-linked cells) and test cells profiled by '
           'single-cell low-pass sequencing (mass-90 cells), by cluster; for clusters 5, 15 and 18, cells from training and test patients that '
           'passed all model-input filters, regardless of attribution, including cells on other slides of the same blood tube (Methods). All Fig. 5a '
           'markers are listed where measured. Markers were counted only when measured in the cell\'s IMC panel '
           '(two cluster 10 cells came from panels without EpCAM). The last column gives the range of the copy-number-altered percentage when '
           'each patient is left out in turn. Cells were selected for profiling in earlier studies and are not a random sample of the atlas. '
           'b, Patients entering each within-cluster embedding analysis (at least three cells of the cluster).')
    wtab = pd.DataFrame({'Cluster': w.cluster, 'Patients (cancers; controls)': [f'{p} ({c}; {k})' for p, c, k in zip(w.patients, w.cancers, w.controls)],
                         'Within-cluster AUROC': w.within_cluster_embedding_auc.map(f2), 'q': w.permutation_q.map(lambda x: f'{x:.3f}')})
    write(mol, 'SupplementaryTable8a_molecular_by_cluster', cap)
    write(wtab, 'SupplementaryTable8b_within_cluster_sample_sizes', cap)
    return mol, wtab


def table7():
    S = pd.read_csv(A / 'study_membership_shapley_shares.csv'); ag = pd.read_csv(A / 'study_membership_profile_agreement.csv')
    keep = [18, 15, 10, 5, 16]
    rows = []
    for (t, st), g in S.groupby(['cancer_type', 'studies'], sort=False):
        g = g.set_index('cluster')
        r = {'Cancer type': t, 'Study': st if st != 'other studies' else 'Other studies', 'Patients': int(g.n.iloc[0])}
        for c in keep:
            r[f'Cluster {c}, % (95% CI)'] = f'{100 * g.share[c]:.0f} ({100 * g.lo[c]:.0f} to {100 * g.hi[c]:.0f})'
        rows.append(r)
    df = pd.DataFrame(rows)
    rho = '; '.join(f'{r.cancer_type} {r.a} vs {r.b}: {r.spearman_23_shares:.2f}' for r in ag.itertuples())
    cap = ('**Supplementary Table 7 | Population contributions by study within cancer types.** Share of the difference in mean log-odds between '
           "each study's cancer patients and the 44 controls carried by each population (population Shapley values; bootstrap 95% CI, 2,000 "
           'replicates), for cancer types drawn from more than one study. Upper tract urothelial carcinoma, uveal melanoma and myeloma each came '
           f'from a single study. Spearman correlation of the 23-population share profiles between studies: {rho}.')
    write(df, 'SupplementaryTable7_shapley_by_study', cap)
    return df


def table8():
    t = pd.read_csv(A / 'composition_baselines.csv')
    df = pd.DataFrame({'Features': t.features.str.replace('cluster means', 'population means').map(lambda x: x[0].upper() + x[1:]),
                       'Model': t.model, 'Training CV pooled AUROC': t.train_cv_mean_fold_auc.map(f2),
                       'Test pooled AUROC (95% CI)': [ci(a, l, h) for a, l, h in zip(t.pooled_auc, t.pooled_lo, t.pooled_hi)],
                       'Test macro AUROC (95% CI)': [ci(a, l, h) for a, l, h in zip(t.macro_auc, t.macro_lo, t.macro_hi)],
                       'SPECTRA minus model, pooled (95% CI)': ['–' if pd.isna(a) else sci(a, l, h) for a, l, h in zip(t.spectra_minus_pooled_diff, t.spectra_minus_pooled_lo, t.spectra_minus_pooled_hi)],
                       'SPECTRA minus model, macro (95% CI)': ['–' if pd.isna(a) else sci(a, l, h) for a, l, h in zip(t.spectra_minus_macro_diff, t.spectra_minus_macro_lo, t.spectra_minus_macro_hi)]})
    cap = ('**Supplementary Table 3 | Composition and population-mean baselines.** Patient-level classifiers fitted on the 1,793 training patients '
           'with fixed settings and scored once on the 757 test patients. Composition: centered log-ratio shares of the 23 populations among each '
           "patient's model-input cells; population means: the mean of the first ten principal components of the patient's cells in each "
           'population (23 × 10). Logistic regression: L2, C = 0.1, class-balanced; gradient boosting: 300 iterations, learning rate 0.05, '
           '15 leaves, class-balanced. Training CV: mean AUROC over the three training folds. Test 95% CIs and paired differences from the stratified '
           'patient bootstrap (4,000 replicates).')
    write(df, 'SupplementaryTable3_composition_baselines', cap)
    return df


def table9():
    ab = pd.read_csv(A / 'ablation_auroc.csv'); lo = pd.read_csv(A / 'ablation_logodds.csv')
    names = pd.read_csv(sx.REPO / 'analyses/figure3_locked6_attribution_20261111/leiden/cluster_names.csv', index_col=0).name
    num = sx.cluster_numbers(); nm = {num[k]: v for k, v in names.items()}
    rows = []
    conds = [f'remove_cl{k}' for k in range(1, 24)]   # keep-only (sufficiency) rows dropped from the paper
    for c in conds:
        g = ab[ab.condition == c].set_index('metric'); l_ = lo[lo.condition == c].set_index('group')
        label = f'Remove cluster {c[9:]} ({nm[int(c[9:])]})' if c.startswith('remove') else {'keep_top10': 'Keep only top-10 attributed', 'keep_top50': 'Keep only top-50 attributed',
                                                                                                'keep_top100': 'Keep only top-100 attributed', 'keep_mass90': 'Keep only mass-90 cells'}[c]
        rows.append({'Condition': label, 'Pooled AUROC': f2(g.auroc['pooled']), 'Macro AUROC': f2(g.auroc['macro']),
                     'Pooled vs random (95% CI)': sci(g.targeted_minus_random['pooled'], g.tmr_lo['pooled'], g.tmr_hi['pooled']),
                     'Macro vs random (95% CI)': sci(g.targeted_minus_random['macro'], g.tmr_lo['macro'], g.tmr_hi['macro']),
                     'Median log-odds change, cancers (random)': f"{sg(l_.median_dlogodds['all cancers'])} ({sg(l_.median_dlogodds_random['all cancers'])})",
                     'Median log-odds change, controls (random)': f"{sg(l_.median_dlogodds['Control'])} ({sg(l_.median_dlogodds_random['Control'])})"})
    # joint removal / keep-only of clusters 5, 10, 15, 18
    jt = pd.read_csv(A / 'joint4_auroc.csv'); js = json.load(open(A / 'joint4_summary.json'))
    for c, label in [('remove_joint4', 'Remove clusters 5, 10, 15 and 18 together')]:   # keep-only joint row dropped
        g = jt[jt.condition == c].set_index('metric'); m = js[c]
        rows.append({'Condition': label, 'Pooled AUROC': f2(g.auroc['pooled']), 'Macro AUROC': f2(g.auroc['macro']),
                     'Pooled vs random (95% CI)': sci(g.targeted_minus_random['pooled'], g.tmr_lo['pooled'], g.tmr_hi['pooled']),
                     'Macro vs random (95% CI)': sci(g.targeted_minus_random['macro'], g.tmr_lo['macro'], g.tmr_hi['macro']),
                     'Median log-odds change, cancers (random)': f"{sg(m['median_dlogodds_cancers'])} ({sg(m['median_dlogodds_cancers_random'])})",
                     'Median log-odds change, controls (random)': f"{sg(m['median_dlogodds_controls'])} ({sg(m['median_dlogodds_controls_random'])})"})
    df = pd.DataFrame(rows)
    cap = ('**Supplementary Table 6a | Removing each population.** Locked-model inference on all '
           '757 test patients. Every cell of one population was removed from every patient (patients without the population keep their intact score). '
           'Each condition is compared with five '
           'matched random draws (the same number of other cells removed). The last row removes the four populations with the largest '
           'share of the cancer-control difference together (median 35% of each patient\'s cells); its random draws use the same number of cells chosen '
           'from the whole bag. Intact pooled AUROC 0.82, macro-averaged 0.82. '
           'Differences from random use the stratified patient bootstrap (4,000 replicates). Per-cancer-type values for six populations are in Supplementary Table 6b.')
    write(df, 'SupplementaryTable6a_population_removal', cap)
    return df


def table8b():
    """Per-cancer-type AUROC change on removing each of six populations, relative to matched random removal, with 95% CIs. Populations: the four with the largest cancer-type-balanced Shapley share of the cancer-control
    difference, plus CTC-like populations 20 and 21, in numeric order."""
    ab = pd.read_csv(A / 'ablation_auroc.csv'); ab = ab[ab.condition.str.startswith('remove_cl')].assign(cluster=lambda x: x.condition.str[9:].astype(int))
    S = sx.REPO / 'analyses/population_shapley_20261202'
    shap = pd.read_csv(S / 'gap_by_population_macro8.csv').sort_values('share', ascending=False)
    cols = sorted(shap.cluster.head(4).astype(int).tolist() + [20, 21])
    nty = pd.read_csv(S / 'gap_share_per_cancer_type_ci.csv').groupby('cancer_type').n.first().sort_values(ascending=False)
    labels = [f'{sx.short(t)} ({n})' for t, n in nty.items()] + ['Macro (8 types)', 'Pooled (713)']
    metric = dict(zip(labels, list(nty.index) + ['macro', 'pooled']))
    names = pd.read_csv(sx.REPO / 'analyses/figure3_locked6_attribution_20261111/leiden/cluster_names.csv', index_col=0).name
    num = sx.cluster_numbers(); nm = {num[k]: v for k, v in names.items()}
    s2 = sci   # three decimals, as Supplementary Table 6a
    jt = pd.read_csv(A / 'joint4_auroc.csv')
    rows = []
    for lab in labels:
        g = ab[ab.metric == metric[lab]].set_index('cluster'); r = {'Cancer type (test patients)': lab}
        for c in cols:
            v = g.targeted_minus_random[c]
            r[f'{c} ({nm[c]})'] = s2(v, g.tmr_lo[c], g.tmr_hi[c])
        j = jt[(jt.condition == 'remove_joint4') & (jt.metric == metric[lab])].iloc[0]
        r['5, 10, 15 and 18 together'] = s2(j.targeted_minus_random, j.tmr_lo, j.tmr_hi)
        rows.append(r)
    df = pd.DataFrame(rows)
    cap = ('**Supplementary Table 6b | Removing each population, by cancer type.** Change in held-out test AUROC when every cell of one population is '
           'removed from every patient, minus the change after removing the same number of random cells (mean of five draws), for the four populations with the largest share of the cancer-control difference with cancer types weighted equally (Supplementary Fig. 4d) and the CK+, CD45/31− CTC-like populations 20 and 21 '
           '(columns, numbered and named as in Fig. 3), and for removing clusters 5, 10, 15 and 18 together (last column), with 95% CIs from the stratified patient bootstrap (4,000 replicates; '
           'each cancer type against the same 44 controls). Exploratory; no correction for multiple comparisons.')
    write(df, 'SupplementaryTable6b_population_removal_by_cancer_type', cap)
    return df


if __name__ == '__main__':
    for f in (table3_amend, table6, table7, table8, table9, table8b):
        r = f(); print(f.__name__); print((r[0] if isinstance(r, tuple) else r).to_string(index=False)[:3000]); print()
