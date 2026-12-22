"""do continuous within-population phenotypes carry information beyond composition, and does
nonlinear aggregation of composition close the gap to SPECTRA?

Features per patient (primary group, all model-input cells, each cell assigned to the 23-cluster atlas by the
registered 15-NN rule in the mass-90 PCA50 space, exactly as attribution/atlas/composition_trained.py):
  composition   23 centred log-ratio cluster shares (proportions + 1e-3 before log, as the registered baseline)
  cluster means mean of the first 10 PCs of the patient's cells in each cluster (23 x 10); a cluster absent from a
                patient takes the training-set mean of that cluster's means; standardized on training patients
Models, fixed settings chosen before scoring (no test tuning): L2 logistic regression (C=0.1, class-balanced) and
histogram gradient boosting (300 iterations, learning rate 0.05, 15 leaves, L2 1.0, class-balanced, random_state 0).
Fit on the 1,793 primary training patients; training 3-fold CV (inherited donor folds) for reference; scored once on the
757 test patients. Pooled and macro AUROC with the shared-control stratified bootstrap (B=4000), paired against SPECTRA.
The atlas clusters were defined on test-cohort cells without labels.
Stage `assign` (CPU) writes runs/.../train_cluster_features.npz; stage `compare` writes aggregate outputs."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
R = REPO / 'runs/figure3_locked6_attribution_20261111'; W = R / 'mass90_leiden'
RUN = REPO / 'runs/cancer_specific_dependencies_20261203'
K, NPC = 23, 10


def assigner():
    from sklearn.neighbors import KNeighborsClassifier
    sys.path.insert(0, str(REPO / 'attribution/population_shapley'))
    from shap_common import FULL, read
    lock = read(FULL / 'model_lock.json')
    with np.load(lock['normalizer']) as z:
        mu, sd = z['mean'], z['scale']
    with np.load(W / 'pca_transform.npz') as z:
        pm, pc = z['mean'], z['components']
    knn = KNeighborsClassifier(15, n_jobs=32).fit(np.load(W / 'mass90_pca50.npy'), np.load(W / 'cluster_primary.npy'))
    return lambda raw: (lambda x: (knn.predict(x), x))(((np.asarray(raw, np.float32) - mu) / sd - pm) @ pc.T)


def per_patient(lab, x):
    cnt = np.bincount(lab, minlength=K); s = np.zeros((K, NPC))
    np.add.at(s, lab, x[:, :NPC])
    return cnt, s


def assign():
    sys.path.insert(0, str(REPO / 'attribution/population_shapley'))
    from shap_common import RawCache
    t = np.load(R / 'train_composition.npz', allow_pickle=True)
    ids = t['donor_id']; f = assigner(); cache = RawCache(set(ids))
    primary = {e['donor_id']: g for g, e in cache.entries.items() if e['primary_evaluation']}; assert len(primary) == 1793
    counts = np.zeros((len(ids), K), np.int64); sums = np.zeros((len(ids), K, NPC))
    for i, d in enumerate(ids):
        lab, x = f(cache.sample(primary[d])['features'].numpy()); counts[i], sums[i] = per_patient(lab, x)
        if (i + 1) % 200 == 0:
            print('assigned', i + 1, flush=True)
    assert (counts == t['counts']).all(), 'cluster counts differ from the registered training assignment'
    np.savez(RUN / 'train_cluster_features.npz', donor_id=ids, label=t['label'], fold=t['fold'], counts=counts, sums=sums)


def clr(c):
    p = c / c.sum(1, keepdims=True); v = np.log(p + 1e-3); return v - v.mean(1, keepdims=True)


def compare():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pkg_common import OUT, Boot, cohort
    t = np.load(RUN / 'train_cluster_features.npz', allow_pickle=True); ytr, fold = t['label'].astype(int), t['fold'].astype(int)
    d = cohort(); ids = d.index.to_numpy()
    cells = pd.read_parquet(R / 'all_cells.parquet', columns=['donor_id'])
    kcl = np.load(W / 'pool_cluster_all_cells.npy')
    code = pd.Categorical(cells.donor_id, categories=ids).codes; assert (code >= 0).all()
    cte = np.zeros((len(ids), K), np.int64); np.add.at(cte, (code, kcl), 1)
    # test embeddings must be in the same mass-90 PCA space as the training features: recompute from the raw caches with
    # the same transform (all_cells_pca50.npy is a different PCA space; as in composition_trained.compare)
    sys.path.insert(0, str(REPO / 'attribution/population_shapley'))
    from shap_common import read
    receipt = read(REPO / 'runs/paper_regeneration_20261109_v1a/data/cache_receipt.json')['slides']
    full = pd.read_parquet(R / 'all_cells.parquet', columns=['donor_id', 'slide_id', 'source_row'])
    f = assigner(); ste = np.zeros((len(ids), K, NPC)); agree = []
    for sid, h in full.groupby('slide_id'):
        lab, x = f(np.load(receipt[sid]['raw_cache'], mmap_mode='r')[h.source_row.to_numpy()])
        agree.append(lab == kcl[h.index.to_numpy()])
        np.add.at(ste, (pd.Categorical(h.donor_id, categories=ids).codes, kcl[h.index.to_numpy()]), x[:, :NPC])
    agree = float(np.concatenate(agree).mean()); assert agree > .999, agree

    def means(cnt, s, fill=None):
        m = s / np.maximum(cnt, 1)[:, :, None]
        if fill is None:
            fill = np.array([m[cnt[:, k] > 0, k].mean(0) for k in range(K)])
        m[cnt == 0] = np.broadcast_to(fill[None], m.shape)[cnt == 0]
        return m.reshape(len(cnt), -1), fill

    mtr, fill = means(t['counts'], t['sums']); mte, _ = means(cte, ste, fill)
    X = {'composition': (clr(t['counts']), clr(cte)),
         'composition + cluster means': (np.hstack([clr(t['counts']), mtr]), np.hstack([clr(cte), mte])),
         'cluster means only': (mtr, mte)}
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=5000))
    lr_plain = lambda: LogisticRegression(C=.1, class_weight='balanced', max_iter=5000)   # registered composition baseline (no scaling)
    hgb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.,
                                                 class_weight='balanced', random_state=0)
    arms = [('composition', 'logistic', lr_plain), ('composition', 'gradient boosting', hgb),
            ('composition + cluster means', 'logistic', lr), ('composition + cluster means', 'gradient boosting', hgb),
            ('cluster means only', 'logistic', lr), ('cluster means only', 'gradient boosting', hgb)]
    bt = Boot(d); spectra = d.probability.to_numpy(); rows = []; res = {}
    sp = bt.ci(spectra)
    rows.append(dict(features='SPECTRA', model='locked transformer', train_cv_mean_fold_auc=np.nan,
                     **{f'{k}_{q}': v for k in ('pooled', 'macro') for q, v in zip(('auc', 'lo', 'hi'), sp[k])}))
    for feat, mname, mk in arms:
        Xtr, Xte = X[feat]
        score = lambda m, A: m.decision_function(A) if hasattr(m, 'decision_function') else m.predict_proba(A)[:, 1]
        cv = [roc_auc_score(ytr[fold == k], score(mk().fit(Xtr[fold != k], ytr[fold != k]), Xtr[fold == k])) for k in range(3)]
        s = score(mk().fit(Xtr, ytr), Xte)
        a = bt.ci(s); df = bt.ci(spectra, s)
        rows.append(dict(features=feat, model=mname, n_features=Xtr.shape[1], train_cv_mean_fold_auc=float(np.mean(cv)),
                         **{f'{k}_{q}': v for k in ('pooled', 'macro') for q, v in zip(('auc', 'lo', 'hi'), a[k])},
                         **{f'spectra_minus_{k}_{q}': v for k in ('pooled', 'macro') for q, v in zip(('diff', 'lo', 'hi'), df[k])}))
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / 'composition_baselines.csv', index=False)
    json.dump(dict(note=__doc__, n_train=int(len(ytr)), n_train_controls=int((ytr == 0).sum()), macro_types=bt.types), open(OUT / 'composition_baselines.json', 'w'), indent=1)
    print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    {'assign': assign, 'compare': compare}[sys.argv[1]]()
