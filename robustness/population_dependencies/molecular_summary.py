"""Molecular and sample-size summaries: aggregate, de-identified tables.

 imc_by_cluster.csv         Figure 5a IMC cells (same selection as validation/single_cell_cnv/figure_data.py
                            per_cell): cells, patients, controls, cancer types, largest single-patient share, and the
                            per-marker denominator (cells whose acquisition panel measured the marker) and positives.
 sequencing_by_cluster.csv  Figure 5b sequenced test cells (mass-90, clusters 20/21/17/10/16): cells, patients, altered
                            cells and %, patients with >=1 altered cell, largest single-patient share, and the
                            leave-one-patient-out range of the altered %.
 cna_by_attribution_group.csv  copy of the existing comparison (top-50 / other mass-90 / other inputs / non-inputs).
 within_cluster_sample_sizes.csv  patients (cancers, controls) entering each within-cluster embedding analysis (>=3 cells).
"""
import importlib.util
import numpy as np
import pandas as pd
from pkg_common import OUT, REPO

spec = importlib.util.spec_from_file_location('fd', REPO / 'validation/single_cell_cnv/figure_data.py')
src = open(REPO / 'validation/single_cell_cnv/figure_data.py').read()
GOOD = eval(src.split('GOOD = ')[1].split('\n')[0]); CLUSTERS = eval(src.split('CLUSTERS = ')[1].split('\n')[0])
MARKERS = eval(src.split('MARKERS = ')[1].split('\n')[0])
LEI = REPO / 'analyses/figure3_locked6_attribution_20261111/leiden'
num = pd.read_csv(LEI / 'cluster_display_numbers.csv').set_index('cluster').number
led = pd.read_csv(REPO / 'cohort/reference_policy/population_patient_ledger.csv', dtype=str).set_index('donor_id')

# ---- IMC (same filter as figure_data.per_cell)
P = pd.read_csv(REPO / 'analyses/imc_linkage_20261111/imc_profiles_private.csv', dtype={'slide_id': str})
P = P[P.slide_id.isin(GOOD) & P.match.isin(['inside nucleus', 'inside expanded cell'])].assign(num=lambda d: d.cluster.map(num))
P = P[P.num.isin(CLUSTERS)].copy(); P['control'] = P.donor_id.map(led.label).eq('0'); P['ctype'] = P.donor_id.map(led.cancer_types)
ref = pd.read_csv(REPO / 'analyses/cnv_attribution_20261112/figure_data/imc_cells.csv'); assert len(ref) == len(P)
rows = []
for c, g in P.groupby('num'):
    r = dict(cluster=int(c), cells=len(g), patients=g.donor_id.nunique(), control_patients=g[g.control].donor_id.nunique(),
             cancer_types=';'.join(sorted(g[~g.control].ctype.unique())), max_cells_one_patient=int(g.donor_id.value_counts().max()))
    for m in MARKERS:
        v = g[f'{m}_pos'] if f'{m}_pos' in g else pd.Series(np.nan, index=g.index)
        meas = v.notna(); r[f'{m}_measured'] = int(meas.sum()); r[f'{m}_positive'] = int(v[meas].isin([True, 'True']).sum())
    rows.append(r)
imc = pd.DataFrame(rows); imc.to_csv(OUT / 'imc_by_cluster.csv', index=False)
miss = P[P.num.eq(10) & P['EpCAM_pos'].isna()] if 'EpCAM_pos' in P else P.iloc[:0]
epcam_note = dict(cluster10_cells=int(P.num.eq(10).sum()), cluster10_epcam_missing=len(miss),
                  slides_with_missing_epcam=sorted(miss.slide_id.unique()) if len(miss) else [])

# ---- sequencing (Figure 5b cells)
T = pd.read_csv(REPO / 'analyses/cnv_attribution_20261112/test_sequenced_cells_private.csv', dtype={'slide_id': str})
S = T[(T.mass90 == True) & T.display_cluster.isin(CLUSTERS)].copy()
assert len(S) == len(pd.read_csv(REPO / 'figures/manuscript_20261111/figure5/sequenced_cells_source.csv'))
rows = []
for c, g in S.groupby('display_cluster'):
    per = g.groupby('donor_id').altered.agg(['size', 'sum'])
    loo = [(g.altered.sum() - per.loc[p, 'sum']) / (len(g) - per.loc[p, 'size']) * 100 for p in per.index if len(g) > per.loc[p, 'size']]
    rows.append(dict(cluster=int(c), cells=len(g), patients=len(per), control_patients=int(g.donor_id.map(led.label).eq('0').groupby(g.donor_id).first().sum()),
                     cancer_types=';'.join(sorted(g.cancer_type.dropna().unique())), altered_cells=int(g.altered.sum()),
                     altered_pct=100 * g.altered.mean(), patients_with_altered_cell=int((per['sum'] > 0).sum()),
                     max_cells_one_patient=int(per['size'].max()), loo_altered_pct_min=min(loo) if loo else np.nan,
                     loo_altered_pct_max=max(loo) if loo else np.nan))
seq = pd.DataFrame(rows); seq.to_csv(OUT / 'sequencing_by_cluster.csv', index=False)
pd.read_csv(REPO / 'analyses/cnv_attribution_20261112/altered_by_attribution_group.csv').to_csv(OUT / 'cna_by_attribution_group.csv', index=False)

# ---- within-cluster embedding analysis sample sizes
w = pd.read_csv(REPO / 'analyses/revision_20261117/within_cluster_permutations/within_cluster_embedding_auc_2000perm.csv')
w = w.assign(cancers=w.patients - w.controls)[['number', 'patients', 'cancers', 'controls', 'within_cluster_embedding_auc', 'permutation_q']]
w.rename(columns={'number': 'cluster'}).sort_values('cluster').to_csv(OUT / 'within_cluster_sample_sizes.csv', index=False)
print(imc.to_string(index=False)); print(epcam_note); print(seq.round(1).to_string(index=False)); print(w.sort_values('number').to_string(index=False))
pd.Series(epcam_note, dtype=object).to_json(OUT / 'imc_epcam_denominator.json')
