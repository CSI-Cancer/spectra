"""molecular evidence for clusters 5, 15 and 18, not only cluster 10.

if no profiled cell is on the exact model-input slide, cells from another slide of the same tube or of the
same patient may be used. Clusters are assigned label-free and without the model: raw BLUE v2 embedding (z0..z511 in
the top-10k source parquet) -> locked normalizer -> atlas PCA50 -> 15-NN on the Leiden atlas (the same rule used for
every model-input cell; composition_trained.assigner). Cells off the model-input slides have no attribution, so they
are members of a population, not high-attribution cells.

Feasibility only (CPU, read-only on the BLUE v2 embedding store, the genomic profile store and the IMC drive):
  seq: every QC-approved sequenced cell (genomic handoff h5) on a slide with a Blue top-10k parquet; matched to a
       candidate cell on the same slide and frame within 10 px; cluster, the three SPECTRA filters (QC only where the
       slide has a QC cache) and the relation of its slide to the patient's model-input slides.
  imc: every IMC folder (slide id) with a Blue parquet; candidate cells on frames named by an ROI file
       ({slide}_{frame}_{b}_{acq}.txt), by cluster. ROI frames are an upper bound until registration places each cell
       inside or outside the ROI.
Outputs: analyses/molecular_clusters_5_15_18_20261222/*_private.csv (patient ids) and summary.csv (counts only)."""
from pathlib import Path
import sys, os, re, json
import numpy as np, pandas as pd, pyarrow.parquet as pq, h5py
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'attribution/atlas'))
sys.path.insert(0, str(REPO / 'model/pipeline'))
from spectra.patient_identity import patient_identity_key as _pkey  # noqa: E402


def pkey(v):
    return _pkey(v) if isinstance(v, str) and v.strip() else None
from composition_trained import assigner  # noqa: E402
from common import read  # noqa: E402
OUT = REPO / 'analyses/molecular_clusters_5_15_18_20261222'; OUT.mkdir(parents=True, exist_ok=True)
BLUE = Path(os.environ.get('SPECTRA_BLUE_ROOT', 'raw/blue')); IMC = Path(os.environ.get('SPECTRA_IMC_ROOT', 'raw/imc'))
H5 = os.environ.get('SPECTRA_CNV_H5', 'raw/qc_approved_genomic_profiles.h5')
QC_T = 0.46509784932900855
NUM = pd.read_csv(REPO / 'analyses/figure3_locked6_attribution_20261111/leiden/cluster_display_numbers.csv').set_index('cluster').number
TARGET = [5, 15, 18, 10]


def blue_index():
    idx = {}
    for sub in ['dlx2', 'dlx3']:
        for f in os.listdir(BLUE / sub):
            if f.endswith('_top10000.parquet'):
                idx.setdefault(f.split('_')[0], BLUE / sub / f)
    return idx


def cohort():
    s = pd.read_csv(os.environ.get('SPECTRA_SLIDE_TABLE', 'data/slides.csv'), dtype=str)
    s['key'] = s.canonical_patient_id.fillna(s.patient_id).map(pkey)
    s['tube'] = s.slide_id.str[:5]
    s['split'] = np.where(s.test.str.lower().isin(['true', '1']), 'test', np.where(s.train.str.lower().isin(['true', '1']), 'train', 'other'))
    prim = s[s.primary_evaluation.str.lower().isin(['true', '1'])]
    rec = read(REPO / 'runs/paper_regeneration_20261109_v1a/data/cache_receipt.json')['slides']
    return s, set(prim.slide_id) & set(rec), rec


def relation(slide, key, s, prim):
    pk = s[s.key == key]
    if pk.empty:
        return 'not a study patient'
    mp = pk[pk.slide_id.isin(prim)]
    if slide in prim:
        return 'model-input slide'
    if slide[:5] in set(mp.slide_id.str[:5]):
        return 'same tube, other slide'
    return 'same patient, other tube'


def slide_cells(path, sid, rec, f):
    cols = ['frame_id', 'x', 'y', 'area', 'DAPI_mean', 'TRITC_mean', 'FITC_mean', 'CY5_mean', 'wbcclass'] + [f'z{i}' for i in range(512)]
    t = pq.read_table(path, columns=cols).to_pandas()
    lab, _ = f(t[[f'z{i}' for i in range(512)]].to_numpy(np.float32))
    t = t[cols[:9]].copy(); t['cluster'] = pd.Series(lab).map(NUM).to_numpy()
    t['pass_wbc'] = t.wbcclass < 0.9
    t['pass_bright'] = t[['TRITC_mean', 'FITC_mean', 'CY5_mean']].max(axis=1) >= 5000
    t['pass_qc'] = np.nan
    if sid in rec:
        q = np.load(rec[sid]['qc_cache'])
        if len(q) == len(t):
            t['pass_qc'] = q <= QC_T
    t['source_row'] = np.arange(len(t))
    return t


def seq(s, prim, rec, blue, f):
    with h5py.File(H5, 'r') as h:
        c = h['cells']; d = pd.DataFrame({k: (c[k].asstr()[:] if c[k].dtype.kind in 'SO' else c[k][:]) for k in ['cell_name', 'slide_id', 'frame_id', 'x', 'y', 'patient_id', 'cancer_type']})
    d['key'] = d.patient_id.map(pkey)
    keys = set(s.key) - {None}
    d = d[d.key.isin(keys) | d.slide_id.isin(set(s.slide_id))]
    rows = []
    for sid, g in d[d.slide_id.isin(blue)].groupby('slide_id'):
        t = slide_cells(blue[sid], sid, rec, f)
        m = g.merge(t, on='frame_id', suffixes=('_seq', ''))
        m = m[(m.x_seq - m.x).abs().le(10) & (m.y_seq - m.y).abs().le(10)]
        m = m.assign(dist=np.hypot(m.x_seq - m.x, m.y_seq - m.y)).sort_values('dist').drop_duplicates('cell_name')
        g = g.merge(m[['cell_name', 'source_row', 'cluster', 'pass_wbc', 'pass_bright', 'pass_qc', 'dist']], on='cell_name', how='left')
        rows.append(g)
        print('seq', sid, len(g), int(g.cluster.notna().sum()), flush=True)
    r = pd.concat(rows)
    r['relation'] = [relation(a, b, s, prim) for a, b in zip(r.slide_id, r.key)]
    r.to_csv(OUT / 'seq_cells_private.csv', index=False)
    return r


def imc(s, prim, rec, blue, f):
    rows = []
    for sid in sorted(os.listdir(IMC)):
        if sid not in blue:
            continue
        rois = [p for p in os.listdir(IMC / sid) if p.endswith('.txt')]
        fr = {}
        for p in rois:
            m = re.fullmatch(rf'{re.escape(sid)}_(\d+)_(-?\d+)_(\d+)\.txt', p)
            if m:
                fr.setdefault(int(m.group(1)), []).append(p)
        if not fr:
            continue
        hit = s[s.slide_id == sid]
        if hit.empty:
            hit = s[s.tube == sid[:5]].head(1)
        key = hit.key.iloc[0] if len(hit) else None
        if key is None:
            continue
        t = slide_cells(blue[sid], sid, rec, f)
        t = t[t.frame_id.isin(fr)].assign(slide_id=sid, key=key, n_roi=lambda x: x.frame_id.map(lambda k: len(fr[k])))
        t['relation'] = relation(sid, key, s, prim)
        rows.append(t)
        print('imc', sid, len(fr), len(t), flush=True)
    r = pd.concat(rows)
    r.to_csv(OUT / 'imc_roi_frame_cells_private.csv', index=False)
    return r


def main():
    s, prim, rec = cohort(); blue = blue_index(); f = assigner()
    split = s.drop_duplicates('key').set_index('key').split
    r = seq(s, prim, rec, blue, f); i = imc(s, prim, rec, blue, f)
    out = []
    for name, d in [('sequenced', r.dropna(subset=['cluster'])), ('IMC ROI frames', i)]:
        d = d.assign(filters=np.where(d.pass_wbc & d.pass_bright & (d.pass_qc != False), 'pass', 'fail'), split=d.key.map(split))
        g = d[d.cluster.isin(TARGET)].groupby(['cluster', 'relation', 'filters']).agg(cells=('key', 'size'), patients=('key', 'nunique'), slides=('slide_id', 'nunique')).reset_index()
        out.append(g.assign(assay=name))
    summ = pd.concat(out)[['assay', 'cluster', 'relation', 'filters', 'cells', 'patients', 'slides']]
    summ.to_csv(OUT / 'summary.csv', index=False); print(summ.to_string(index=False))
    json.dump(dict(seq_cells=int(len(r)), seq_matched=int(r.cluster.notna().sum()), imc_cells=int(len(i))), open(OUT / 'counts.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
