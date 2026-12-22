"""IMC, step A: cells already linked to IMC (validation/imc link tables: every top-10k candidate cell
mapped inside a QC-passing registered ROI), each re-assigned to the 23-cluster atlas from its raw embedding, with the
three SPECTRA filters recomputed (frozen QC-v1 on the raw embedding), whether or not it was a model input.
Earlier, only model-input cells carried a cluster label, so cells of clusters 5, 15 and 18 that failed no filter but
sat on non-primary slides, or were not model inputs, were not counted.
Marker values are the existing link-table values (raw mean counts in a 4-px disk; the 40x table has none). Slide
signal quality from analyses/imc_linkage_20261111/imc_signal_by_roi_private.csv decides usability, as before.
Output: analyses/molecular_clusters_5_15_18_20261222/imc_linked_cells_v2_private.csv and imc_linked_summary.csv."""
from pathlib import Path
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / 'src'))
from feasibility import cohort, relation, assigner, OUT  # noqa: E402
from expanded import blue_index, annotate, COLS, Z  # noqa: E402
from spectra.quality import FrozenQCModel  # noqa: E402
L = REPO / 'analyses/imc_linkage_20261111'
TABLES = ['linked_cells_private', 'linked_cells_train_private', 'linked_cells_train_078708_private', 'linked_cells_train_ctrl_private', 'linked_cells_mcd_private']
GOOD = {'055048', '0750910', '075469', '09E3D02', '0A63004', '0A73E07', '0A73E08', '0A78F08', '0B86902', '078708', '0ADD705', '0ADD708', '059588', '0A9AC01'}


def main():
    s, prim, rec = cohort(); top, _ = blue_index(); f = assigner(); qc = FrozenQCModel.load(REPO / 'models/qc/qc_v1.json')
    by_slide = s.drop_duplicates('slide_id').set_index('slide_id').key; by_tube = s.drop_duplicates('tube').set_index('tube').key
    parts = []
    for name in TABLES:
        d = pd.read_parquet(L / f'{name}.parquet'); d['table'] = name
        parts.append(d.drop(columns=[c for c in ['cluster', 'mass90', 'top50', 'relevance', 'positive_rank', 'donor_id', 'label', 'split', 'model_input'] if c in d]))
    d = pd.concat(parts, ignore_index=True)
    out = []
    for sid, g in d.groupby('slide_id'):
        t = pq.read_table(top[sid], columns=COLS + Z).to_pandas()
        a = annotate(t, f, qc).iloc[g.source_row.astype(int).to_numpy()].reset_index(drop=True)
        assert np.allclose(a.x.to_numpy(), g.x.to_numpy()) and np.allclose(a.y.to_numpy(), g.y.to_numpy()), sid
        g = g.reset_index(drop=True)
        g[['cluster', 'qc_unusable', 'pass_qc', 'pass_wbc', 'pass_bright', 'pass_filters']] = a[['cluster', 'qc_unusable', 'pass_qc', 'pass_wbc', 'pass_bright', 'pass_filters']].to_numpy()
        mi = np.zeros(len(g), bool)
        if sid in rec and sid in prim:
            idx = set(np.load(rec[sid]['indices']).tolist()); mi = g.source_row.astype(int).isin(idx).to_numpy()
        g['model_input'] = mi
        g['key'] = by_slide.get(sid, by_tube.get(sid[:5]))
        g['relation'] = relation(sid, g.key.iloc[0], s, prim)
        g['usable_signal'] = sid in GOOD
        out.append(g); print(sid, len(g), flush=True)
    r = pd.concat(out, ignore_index=True).drop_duplicates(['slide_id', 'source_row'])
    r.to_csv(OUT / 'imc_linked_cells_v2_private.csv', index=False)
    summ = r.groupby(['cluster', 'relation', 'pass_filters', 'usable_signal']).agg(cells=('source_row', 'size'), patients=('key', 'nunique'), slides=('slide_id', 'nunique'),
                                                                               model_input=('model_input', 'sum')).reset_index()
    summ.to_csv(OUT / 'imc_linked_summary.csv', index=False)
    print(summ[summ.cluster.isin([5, 15, 18, 10])].to_string(index=False))


if __name__ == '__main__':
    main()
