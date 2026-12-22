"""CPU checks on saved outputs (no inference):
 1. MGUS/SMM sensitivity: myeloma, macro and pooled AUROC with smoldering myeloma removed from the cancer class.
    (No MGUS among the test patients.)
 2. Study membership: within cancer types drawn from several studies, population Shapley gap shares
    (each study's cancers vs the common 44 controls) per study, with bootstrap CIs; agreement of the 23-population share
    profiles between studies (Spearman). Single-study types (UTUC, uveal melanoma, myeloma) cannot be separated from study.
 3. Macro AUROC beside pooled for existing comparisons: CTC-like and CK-gated cells per slide, and the
    Figure 4d cell removals (registered removal outputs).
Aggregate outputs only."""
import json
import numpy as np
import pandas as pd
from pkg_common import OUT, REPO, Boot, auc, cohort
from scipy.stats import spearmanr

OUT.mkdir(parents=True, exist_ok=True)
d = cohort(); res = {}

# ---- 1. SMM sensitivity
s = d.probability.to_numpy()
bt = Boot(d)
full = bt.ci(s)
dx = d[~d.mm_state.eq('SMM')]; bx = Boot(dx); nosmm = bx.ci(dx.probability.to_numpy())
res['smm_sensitivity'] = dict(mm_states_test=d[d.type == 'Multiple Myeloma'].mm_state.value_counts().to_dict(),
                              all=dict(pooled=full['pooled'], macro=full['macro'], myeloma=full['Multiple Myeloma']),
                              without_smm=dict(pooled=nosmm['pooled'], macro=nosmm['macro'], myeloma=nosmm['Multiple Myeloma'],
                                               myeloma_n=int((dx.type == 'Multiple Myeloma').sum())))

# ---- 2. study membership, population Shapley
SH = REPO / 'runs/population_shapley_20261202/donors'
phi = pd.concat([pd.read_parquet(SH / f'{i}.parquet') for i in d.index])
P = phi.pivot_table(index='donor_id', columns='cluster', values='phi', aggfunc='mean', fill_value=0.).reindex(d.index).fillna(0.)
C = P[d.label == 0].to_numpy()
groups = {'Bladder': {'USC-BCa': ['USC-BCa']}, 'Prostate': {'MDAnd': ['MDAnd']}, 'Lung': {'SU': ['SU']},
          'Pancreatic': {'PANCEUS': ['PANCEUS']}, 'Breast': {'S1416': ['S1416'], 'BC-OPT': ['BC-OPT']}}
rng = np.random.default_rng(20261203); rows = []; prof = {}
for t, named in groups.items():
    ca = d[(d.label == 1) & (d.type == t)]
    used = sum(named.values(), [])
    sets = {**{k: ca[ca.study.isin(v)] for k, v in named.items()}, 'other studies': ca[~ca.study.isin(used)]}
    for k, g in sets.items():
        A = P.loc[g.index].to_numpy(); gap = A.mean(0) - C.mean(0); sh = gap / gap.sum(); prof[(t, k)] = sh
        bs = []
        for _ in range(2000):
            gb = A[rng.integers(0, len(A), len(A))].mean(0) - C[rng.integers(0, len(C), len(C))].mean(0); bs.append(gb / gb.sum())
        bs = np.array(bs)
        for j, c in enumerate(P.columns):
            rows.append(dict(cancer_type=t, studies=k, n=len(g), study_list=';'.join(sorted(g.study.unique())), cluster=int(c), share=sh[j],
                             lo=np.quantile(bs[:, j], .025), hi=np.quantile(bs[:, j], .975)))
S = pd.DataFrame(rows); S.to_csv(OUT / 'study_membership_shapley_shares.csv', index=False)
agree = []
for t, named in groups.items():
    keys = [k for (tt, k) in prof if tt == t]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            agree.append(dict(cancer_type=t, a=keys[i], b=keys[j], spearman_23_shares=spearmanr(prof[(t, keys[i])], prof[(t, keys[j])]).correlation))
pd.DataFrame(agree).to_csv(OUT / 'study_membership_profile_agreement.csv', index=False)
res['study_membership'] = dict(single_study_types={t: sorted(d[(d.label == 1) & (d.type == t)].study.unique())
                                                   for t in ['Upper Tract Urothelial Carcinoma', 'Uveal Melanoma', 'Multiple Myeloma']},
                               profile_agreement=agree)

# ---- 3. macro beside pooled for existing comparisons
cnt = pd.read_csv(REPO / 'analyses/bluev2_ctc_comparison_20261110_v1b/private_primary_patient_counts.csv', dtype={'donor_id': str}).set_index('donor_id')
cnt = cnt[cnt.pool == 'model_input'] if 'pool' in cnt else cnt
rem = pd.read_csv(REPO / 'analyses/figure3_locked6_attribution_20261111/removal_per_patient_private.csv', dtype={'donor_id': str}).set_index('donor_id')
mac = []
for name, v in [('SPECTRA', d.probability), ('CTC-like per slide', cnt.CTC_like_per_slide.reindex(d.index)), ('CK-gated per slide', cnt.CK_gate_per_slide.reindex(d.index))] + \
        [(f'remove {c} (targeted)', rem[f'{c}_removed'].reindex(d.index)) for c in ['CK_gate', 'CTC_like', 'top10', 'top50', 'mass90']] + \
        [(f'remove {c} (matched random)', rem[f'{c}_random'].reindex(d.index)) for c in ['CK_gate', 'CTC_like', 'top10', 'top50', 'mass90']]:
    assert v.notna().all(), name
    r = bt.ci(v.to_numpy())
    mac.append(dict(comparison=name, pooled=r['pooled'][0], pooled_lo=r['pooled'][1], pooled_hi=r['pooled'][2],
                    macro=r['macro'][0], macro_lo=r['macro'][1], macro_hi=r['macro'][2]))
pd.DataFrame(mac).to_csv(OUT / 'macro_beside_pooled_existing.csv', index=False)
res['macro_types'] = bt.types
json.dump(res, open(OUT / 'cpu_checks_summary.json', 'w'), indent=1, default=float)
print(json.dumps(res['smm_sensitivity'], indent=1, default=float))
print(pd.DataFrame(mac).round(3).to_string(index=False))
print(S[S.cluster.isin([10, 18, 15])].pivot_table(index=['cancer_type', 'studies', 'n'], columns='cluster', values='share').round(2))
print(pd.DataFrame(agree).round(2).to_string(index=False))
