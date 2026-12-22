"""Version 2 of feasibility.py: every QC-approved sequenced cell of a
study patient, on any slide of that patient, placed in the 23-cluster atlas label-free, with its copy-number call.

Changes from feasibility.py (whose checks passed: atlas cluster and source row agree 190/190 with the earlier test
linkage; recomputed filters agree 782/782 with the model-input index files):
  - slides from dlx2/dlx3 and the -pending folders on the BLUE v2 embedding store (read-only);
  - a sequenced cell not among the slide's top-10,000 candidates is looked up in the full-slide parquet (frames
    needed only), so it can be clustered; such cells could never be model inputs and are flagged in_pool=False;
  - the image-quality filter is computed for every cell with the frozen QC-v1 model on its raw embedding (checked
    against the QC cache on cohort slides), so filter status is known on every slide;
  - patient from the genomic handoff, else from the study slide table by slide, else by tube (first 5 characters);
  - copy-number calls from validation/single_cell_cnv/caller.py (unchanged first-pass caller).
Model-input status on cohort primary slides is read from the exact index files. Cells off the model-input slides
have no attribution: they describe population members, not the cells SPECTRA weighted. Exploratory, descriptive;
picked cells are a biased sample (chosen at the microscope, mostly as candidate tumour cells).
Outputs (analyses/molecular_clusters_5_15_18_20261222): seq_cells_v2_private.csv, summary_v2.csv (no ids), checks_v2.json."""
from pathlib import Path
import sys, os, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'validation/single_cell_cnv'))
from feasibility import cohort, relation, pkey, assigner, NUM, QC_T, OUT, TARGET  # noqa: E402
from spectra.quality import FrozenQCModel  # noqa: E402
import caller as K  # noqa: E402
BLUE = Path(os.environ.get('SPECTRA_BLUE_ROOT', 'raw/blue')); Z = [f'z{i}' for i in range(512)]
COLS = ['frame_id', 'x', 'y', 'area', 'DAPI_mean', 'TRITC_mean', 'FITC_mean', 'CY5_mean', 'wbcclass']


def blue_index():
    top, full = {}, {}
    for sub in ['dlx2', 'dlx3', 'dlx2-pending', 'dlx3-pending']:
        for f in os.listdir(BLUE / sub):
            if f.endswith('_top10000.parquet'):
                top.setdefault(f.split('_')[0], BLUE / sub / f)
            elif f.endswith('.parquet'):
                full.setdefault(f[:-8], BLUE / sub / f)
    return top, full


def annotate(t, f, qc):
    z = t[Z].to_numpy(np.float32)
    lab, _ = f(z)
    out = t[COLS].copy()
    out['cluster'] = pd.Series(lab).map(NUM).to_numpy()
    out['qc_unusable'] = qc.predict_proba(z.astype(np.float64))
    out['pass_qc'] = out.qc_unusable <= QC_T
    out['pass_wbc'] = out.wbcclass < 0.9
    out['pass_bright'] = out[['TRITC_mean', 'FITC_mean', 'CY5_mean']].max(axis=1) >= 5000
    out['pass_filters'] = out.pass_qc & out.pass_wbc & out.pass_bright
    return out


def match(g, t):
    m = g.merge(t, on='frame_id', suffixes=('_seq', ''))
    m = m[(m.x_seq - m.x).abs().le(10) & (m.y_seq - m.y).abs().le(10)]
    return m.assign(dist=np.hypot(m.x_seq - m.x, m.y_seq - m.y)).sort_values('dist').drop_duplicates('cell_name')


def main():
    s, prim, rec = cohort(); top, full = blue_index(); f = assigner(); qc = FrozenQCModel.load(REPO / 'models/qc/qc_v1.json')
    C = K.call_all()
    C['key'] = C.patient_id.map(pkey)
    by_slide = s.drop_duplicates('slide_id').set_index('slide_id').key
    by_tube = s.drop_duplicates('tube').set_index('tube').key
    C['key'] = C.key.where(C.key.isin(set(s.key) - {None}), C.slide_id.map(by_slide))
    C['key'] = C.key.fillna(C.slide_id.str[:5].map(by_tube))
    C = C[C.key.notna() & C.frame_id.notna()].copy(); C['frame_id'] = C.frame_id.astype(int)
    keep = ['cell_name', 'slide_id', 'frame_id', 'x', 'y', 'key', 'cancer_type', 'altered', 'altered_fraction', 'noise_sigma', 'n_events', 'total_binned_reads']
    rows, checks = [], dict(qc_vs_cache=[], slides_no_parquet=[])
    for sid, g in C[keep].groupby('slide_id'):
        g = g.copy(); got = []
        if sid in top:
            t = pq.read_table(top[sid], columns=COLS + Z).to_pandas(); t['source_row'] = np.arange(len(t))
            a = annotate(t, f, qc); a['source_row'] = t.source_row.to_numpy()
            if sid in rec:
                q = np.load(rec[sid]['qc_cache'])
                checks['qc_vs_cache'].append(float(np.mean((q <= QC_T) == a.pass_qc.to_numpy())))
                idx = np.zeros(len(a), bool); idx[np.load(rec[sid]['indices'])] = True; a['model_input'] = idx & (sid in prim)
            m = match(g, a); got.append(m.assign(in_pool=True))
        miss = g[~g.cell_name.isin(pd.concat(got).cell_name if got else [])]
        if len(miss) and sid in full:
            t = pq.read_table(full[sid], columns=COLS + Z, filters=[('frame_id', 'in', sorted(miss.frame_id.unique().tolist()))]).to_pandas()
            if len(t):
                got.append(match(miss, annotate(t, f, qc)).assign(in_pool=False))
        if sid not in top and sid not in full:
            checks['slides_no_parquet'].append(sid)
        cols = ['cell_name', 'cluster', 'qc_unusable', 'pass_qc', 'pass_wbc', 'pass_bright', 'pass_filters', 'in_pool', 'dist', 'area', 'DAPI_mean', 'TRITC_mean', 'FITC_mean', 'CY5_mean']
        cols += [c for c in ['source_row', 'model_input'] if got and c in pd.concat(got)]
        g = g.merge(pd.concat(got)[cols], on='cell_name', how='left') if got else g
        rows.append(g); print(sid, len(g), int(g.get('cluster', pd.Series(dtype=float)).notna().sum()), flush=True)
    r = pd.concat(rows, ignore_index=True)
    r['relation'] = [relation(a, b, s, prim) for a, b in zip(r.slide_id, r.key)]
    r['model_input'] = r.get('model_input', pd.Series(False, index=r.index)).fillna(False)
    split = s.drop_duplicates('key').set_index('key').split; r['split'] = r.key.map(split)
    r.to_csv(OUT / 'seq_cells_v2_private.csv', index=False)
    summarize(r)
    checks.update(cells=int(len(r)), clustered=int(len(c)), qc_vs_cache_min=min(checks['qc_vs_cache']) if checks['qc_vs_cache'] else None)
    checks['qc_vs_cache'] = len(checks['qc_vs_cache'])
    json.dump(checks, open(OUT / 'checks_v2.json', 'w'), indent=1)
    print(checks)


def summarize(r):
    c = r[r.cluster.notna()].copy()
    for k in ['model_input', 'pass_filters', 'in_pool']:
        c[k] = c[k].astype('boolean').fillna(False).astype(bool)
    c['status'] = np.select([c.model_input, c.pass_filters & c.in_pool, c.pass_filters], ['model input', 'passes filters, candidate pool', 'passes filters, outside pool'], 'fails a filter')
    summ = c.groupby(['cluster', 'relation', 'status']).agg(cells=('cell_name', 'size'), patients=('key', 'nunique'), slides=('slide_id', 'nunique'), altered=('altered', 'sum')).reset_index()
    summ.to_csv(OUT / 'summary_v2.csv', index=False)
    print(summ[summ.cluster.isin(TARGET)].to_string(index=False))
    return c


if __name__ == '__main__':
    if sys.argv[1:] == ['summarize']:
        summarize(pd.read_csv(OUT / 'seq_cells_v2_private.csv', dtype={'slide_id': str})); sys.exit()
    main()
