"""Macro-averaged AUROCs (8 cancer types with >=10 test patients, audited reporting types, shared-control bootstrap) beside
the pooled AUROCs quoted in the manuscript text, so that every AUROC mention can be labelled pooled or macro. Aggregate output only: analyses/cancer_specific_dependencies_20261203/macro_labels.csv."""
import numpy as np
import pandas as pd
from pkg_common import OUT, REPO, ATTR, Boot, cohort

d = cohort(); bt = Boot(d); rows = []


def add(name, s, sub=None):
    dd = d if sub is None else d[sub]
    b = bt if sub is None else Boot(dd)
    r = b.ci(np.asarray(s if sub is None else s[sub], float))
    rows.append(dict(quantity=name, pooled=r['pooled'][0], pooled_lo=r['pooled'][1], pooled_hi=r['pooled'][2],
                     macro=r['macro'][0], macro_lo=r['macro'][1], macro_hi=r['macro'][2]))


# marker counts as in Figure 4 (summed over analysed slides; reference-distance CTC-like definition)
m = pd.read_csv(REPO / 'analyses/bluev2_ctc_distance_20261123/private_primary_patient_counts.csv', dtype={'donor_id': str}).set_index('donor_id').reindex(d.index)
for c in ['CK_gate', 'CTC_like', 'CTCs']:
    add(f'{c} count per patient', m[c].to_numpy())
# SPECTRA in the 197 cancer patients without CK-gated cells (all 44 controls kept)
sub = (m.CK_gate.to_numpy() == 0) | (d.label.to_numpy() == 0)
add('SPECTRA, cancers with no CK-gated cell vs all controls', d.probability.to_numpy(), sub)
# individual ensemble members
for s_ in [17, 29, 43]:
    p = pd.read_csv(REPO / f'runs/reference_control_test_20261110_v1a/private_seed_{s_}_group_predictions.csv', dtype={'donor_id': str})
    p = p[p.primary_evaluation.astype(str) == 'True'].set_index('donor_id').reindex(d.index)
    add(f'ensemble member seed {s_}', p.logit.to_numpy())
# cluster abundance (share of model-input cells), each population
cells = pd.read_parquet(ATTR / 'all_cells.parquet', columns=['donor_id'])
k = np.load(ATTR / 'mass90_leiden/pool_cluster_all_cells.npy')
num = pd.read_csv(REPO / 'analyses/figure3_locked6_attribution_20261111/leiden/cluster_display_numbers.csv').set_index('cluster').number
code = pd.Categorical(cells.donor_id, categories=d.index).codes
cnt = np.zeros((len(d), 23)); np.add.at(cnt, (code, k), 1); share = cnt / cnt.sum(1, keepdims=True)
ab = []
for j in range(23):
    o = bt.metrics(share[:, j]); ab.append(dict(cluster=int(num[j]), pooled=o['pooled'], macro=o['macro']))
AB = pd.DataFrame(ab).sort_values('cluster'); AB.to_csv(OUT / 'abundance_auroc_pooled_macro.csv', index=False)
R = pd.DataFrame(rows); R.to_csv(OUT / 'macro_labels.csv', index=False)
print(R.round(3).to_string(index=False)); print(AB.round(3).to_string(index=False))
dev = lambda x: (x - .5).abs()
print('abundance pooled range', AB.pooled.min().round(2), AB.pooled.max().round(2), 'macro range', AB.macro.min().round(2), AB.macro.max().round(2))
print('n within 0.40-0.60 pooled', int(AB.pooled.between(.4, .6).sum()), 'macro', int(AB.macro.between(.4, .6).sum()))
