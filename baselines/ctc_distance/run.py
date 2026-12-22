"""BLUE v2 cell classes with a reference-distance "Unclassified" category.

Frozen classifier and encoder, no refitting. For every SPECTRA model-input cell (all three filters) on all
6,049 selected slides: ten-class argmax as in runs/bluev2_ctc_comparison_20261110_v1b, then the cell is
Unclassified if it lies outside its assigned class's reference distribution:

  space     classifier-standardised 512-D embedding -> PCA50 fitted on the 32,225 labelled reference cells
            (embed_reference.py: 2,166 curated rare cells + 30,059 labelled leukocytes)
  statistic mean Euclidean distance to the 10 nearest reference cells of the assigned class
  threshold 95th percentile of the same statistic among that class's reference cells (leave-one-out)

The 95th-percentile rule was chosen on principle (only rule addressing extrapolation; threshold
from reference cells only); test AUROC was flat across all candidate rules.
The 99th percentile is kept as a sensitivity column. CK gate unchanged (CK > 40,000 and CD45/CD31 < 10,000).
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '8'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import sys, json, importlib.util, hashlib
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'model/pipeline'))
from common import ROOT as MAIN, read, local  # noqa: E402
BLUE = REPO / 'runs/bluev2_ctc_comparison_20261110_v1b'
OUT = REPO / 'analyses/bluev2_ctc_distance_20261123'; REF = OUT / 'reference'
RUN = REPO / 'runs/bluev2_ctc_distance_20261123'; (RUN / 'slides').mkdir(parents=True, exist_ok=True)
CLASSES = ['Large Nuclei', 'imCTCs', 'CTCs', 'pcCTCs', 'CECs', 'Megakaryocytes', 'Fibroblasts', 'Lymph', 'Gran', 'Mono']
UNC = 10; K = 10; B = 4000; SEED = 20261111
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

spec = importlib.util.spec_from_file_location('bluev2', BLUE / 'package/Phenotyping.py')
ph = importlib.util.module_from_spec(spec); spec.loader.exec_module(ph)
model = ph.load_model(BLUE / 'package/BLUEV2_LR_weights.npz')
std = lambda z: (np.asarray(z, np.float64) - model['scaler_mean']) / model['scaler_scale']

Zr = np.load(REF / 'reference_z512.npy'); yr = np.load(REF / 'reference_labels.npy')
pca = PCA(50, random_state=17).fit(std(Zr)); Pr = pca.transform(std(Zr)).astype(np.float32); rn2 = (Pr ** 2).sum(1)


def knn_dist(Q, cls, exclude_self=False):
    out = np.empty(len(Q), np.float32); kk = K + 1 if exclude_self else K
    for c in np.unique(cls):
        qi = np.flatnonzero(cls == c); R = Pr[yr == c]; r2 = rn2[yr == c]
        for s in range(0, len(qi), 4096):
            q = Q[qi[s:s + 4096]]
            d2 = np.maximum((q ** 2).sum(1)[:, None] + r2[None] - 2 * q @ R.T, 0)
            part = np.sort(np.partition(d2, kk - 1, axis=1)[:, :kk], 1)
            out[qi[s:s + 4096]] = np.sqrt(part[:, 1:] if exclude_self else part).mean(1)
    return out


ref_d = knn_dist(Pr, yr, exclude_self=True)
T95 = np.array([np.quantile(ref_d[yr == c], .95) for c in range(10)], np.float32)
T99 = np.array([np.quantile(ref_d[yr == c], .99) for c in range(10)], np.float32)

inv = pd.read_csv(MAIN / 'cohort/local_cache_inventory.csv', dtype=str, usecols=['slide_id', 'source'])
receipt = read(MAIN / 'data/cache_receipt.json')['slides']
rows = []
for i, (slide, source) in enumerate(inv.itertuples(index=False)):
    f = RUN / 'slides' / f'{slide}.npz'
    rec = receipt[slide]; idx = np.load(rec['indices'])
    src = pd.read_parquet(local(source), columns=['TRITC_mean', 'CY5_mean'])
    gate = ((src.TRITC_mean.to_numpy() > 40000) & (src.CY5_mean.to_numpy() < 10000))[idx]
    if f.exists():
        d = np.load(f); arg, dist = d['argmax'], d['distance']
    else:
        z = np.asarray(np.load(local(rec['raw_cache']), mmap_mode='r')[idx], np.float32)
        arg = ph.predict_probabilities(z, model).argmax(1).astype(np.int8) if len(z) else np.zeros(0, np.int8)
        saved = np.load(BLUE / 'slides' / slide / 'classes.npz')['class_id'][idx]
        np.testing.assert_array_equal(saved, arg)  # same argmax as the published enumeration
        dist = knn_dist(pca.transform(std(z)).astype(np.float32), arg) if len(z) else np.zeros(0, np.float32)
        np.savez_compressed(f, source_row=idx.astype(np.int32), argmax=arg, distance=dist.astype(np.float32))
    call95 = np.where(dist <= T95[arg], arg, UNC); call99 = np.where(dist <= T99[arg], arg, UNC)
    r = dict(slide_id=slide, assessed_events=len(idx), CK_gate=int(gate.sum()))
    c95 = np.bincount(call95, minlength=11); c99 = np.bincount(call99, minlength=11); ca = np.bincount(arg, minlength=10)
    for k, n in enumerate(CLASSES):
        r[n] = int(c95[k]); r[n + '_99th'] = int(c99[k]); r[n + '_argmax'] = int(ca[k])
    r['Unclassified'] = int(c95[UNC]); r['Unclassified_99th'] = int(c99[UNC])
    r['CK_gate_Unclassified'] = int((gate & (call95 == UNC)).sum())
    r['CK_gate_CTC_like'] = int((gate & np.isin(call95, [1, 2, 3])).sum())
    rows.append(r)
    if i % 500 == 0:
        print('slides', i, '/', len(inv), flush=True)
slides = pd.DataFrame(rows)
for suf in ['', '_99th', '_argmax']:
    slides['CTC_like' + suf] = slides[['imCTCs' + suf, 'CTCs' + suf, 'pcCTCs' + suf]].sum(1)
assert (slides[CLASSES].sum(1) + slides.Unclassified).eq(slides.assessed_events).all()
slides.to_csv(OUT / 'slide_counts.csv', index=False)

# patients: primary slides, summed (same aggregation as bluev2_ctc_comparison_20261110_v1b/report.py)
manifest = pd.read_csv(MAIN / 'cohort/all_groups.csv', dtype={'slide_id': str})
primary = manifest[manifest.primary_evaluation][['slide_id', 'donor_id']]
cols = [c for c in slides.columns if c != 'slide_id']
pat = primary.merge(slides, on='slide_id', validate='one_to_one').groupby('donor_id').agg(slides=('slide_id', 'nunique'), **{c: (c, 'sum') for c in cols}).reset_index()
old = pd.read_csv(REPO / 'analyses/bluev2_ctc_comparison_20261110_v1b/private_primary_patient_counts.csv')
old = old[old.pool.eq('model_input')]
meta = ['donor_id', 'patient_id', 'friendly_id', 'label', 'cancer_types', 'study', 'split', 'fold', 'primary_reference_control', 'primary_cancer_vs_reference_eligible', 'control_population']
pat = pat.merge(old[meta + ['CTC_like', 'CK_gate', 'assessed_events']].rename(columns={'CTC_like': '_old_ctc', 'CK_gate': '_old_ck', 'assessed_events': '_old_n'}), on='donor_id', validate='one_to_one')
assert (pat._old_ctc == pat.CTC_like_argmax).all() and (pat._old_ck == pat.CK_gate).all() and (pat._old_n == pat.assessed_events).all()
pat = pat.drop(columns=['_old_ctc', '_old_ck', '_old_n']); pat.insert(1, 'pool', 'model_input')
for c in ['CTC_like', 'CK_gate', 'Unclassified', *CLASSES, 'CTC_like_99th', 'CTC_like_argmax']:
    pat[c + '_per_slide'] = pat[c] / pat.slides
pat.to_csv(OUT / 'private_primary_patient_counts.csv', index=False)

# descriptive medians (2,550 primary-analysis patients) and test detection AUROC (713 cancers vs 44 reference controls)
m = pat[pat.primary_cancer_vs_reference_eligible]
show = ['assessed_events', 'CTC_like', 'imCTCs', 'CTCs', 'pcCTCs', 'Large Nuclei', 'CECs', 'Megakaryocytes', 'Fibroblasts', 'Lymph', 'Gran', 'Mono', 'Unclassified', 'CK_gate', 'CTC_like_99th', 'CTC_like_argmax']
med = pd.DataFrame({'median_per_patient': m[show].median(), 'median_cancer': m[m.label.eq(1)][show].median(), 'median_control': m[m.label.eq(0)][show].median(),
                    'share_of_inputs_pooled': m[show].sum() / m.assessed_events.sum()})
med.loc['Immune-like (Lymph+Gran+Mono)'] = [(m.Lymph + m.Gran + m.Mono).median(), (m.Lymph + m.Gran + m.Mono)[m.label.eq(1)].median(), (m.Lymph + m.Gran + m.Mono)[m.label.eq(0)].median(), (m.Lymph + m.Gran + m.Mono).sum() / m.assessed_events.sum()]
med.to_csv(OUT / 'class_medians_primary_patients.csv')
t = pat[pat.split.eq('test') & (pat.label.eq(1) | pat.primary_reference_control)]
y = t.label.astype(int).to_numpy(); rng = np.random.default_rng(SEED)
ci_, co_ = np.flatnonzero(y == 1), np.flatnonzero(y == 0); assert len(ci_) == 713 and len(co_) == 44
boot = [np.r_[rng.choice(ci_, len(ci_)), rng.choice(co_, len(co_))] for _ in range(B)]
auc = []
for c in ['CTC_like', 'CTCs', 'imCTCs', 'pcCTCs', 'Unclassified', 'CK_gate', 'CTC_like_99th', 'CTC_like_argmax', 'Large Nuclei', 'CECs', 'Megakaryocytes', 'Fibroblasts']:
    s = t[c + '_per_slide'].to_numpy() if c + '_per_slide' in t else (t[c] / t.slides).to_numpy()
    bs = [roc_auc_score(y[b], s[b]) for b in boot]
    auc.append(dict(marker=c, AUROC=roc_auc_score(y, s), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), cases=len(ci_), controls=len(co_)))
auc = pd.DataFrame(auc); auc.to_csv(OUT / 'test_detection_AUROC.csv', index=False)
json.dump(dict(rule='reference distance, 95th percentile of assigned class (k=10, PCA50 on classifier-standardised reference embeddings)',
               thresholds_95=T95.tolist(), thresholds_99=T99.tolist(), reference_cells=int(len(yr)), slides=int(len(slides)),
               input_cells=int(slides.assessed_events.sum()), unclassified_share=float(slides.Unclassified.sum() / slides.assessed_events.sum()),
               CK_gate_unclassified_share=float(slides.CK_gate_Unclassified.sum() / slides.CK_gate.sum()),
               reference_sha256={p.name: sha(p) for p in [REF / 'reference_z512.npy', REF / 'reference_labels.npy']},
               bootstrap=dict(B=B, seed=SEED)), open(OUT / 'summary.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(med.round(3).to_string()); print(auc.round(3).to_string())
