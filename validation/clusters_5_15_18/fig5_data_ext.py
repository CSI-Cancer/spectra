"""Figure 5 extension: clusters 5, 15 and 18 added under an expanded inclusion rule; the five existing
clusters (validation/single_cell_cnv/figure_data.py) are left unchanged.

Expanded rule: cells from the patient's model-input slides or other slides of the SAME blood tube (not other
tubes), assigned to the 23-cluster atlas as every model-input cell is (15-NN in the atlas PCA space), that pass the three
SPECTRA input filters and lie in the slide's candidate pool (top-10,000 atypical events), i.e. model-input-eligible.
No attribution requirement (unscanned slides have none).
  Sequencing: expanded.py output seq_cells_v2_private.csv, CNV calls caller.py (same as Fig. 5b).
  IMC: imc_readout.py profiles (new same-tube slides and earlier usable-signal slides), cells segmented (inside nucleus or
  expanded cell) in ROIs with usable signal (CD45 p99.9 >= 10 counts). Marker calls segment_openimc.call_positive.
Outputs (no patient identifiers) in analyses/molecular_clusters_5_15_18_20261222/figure5_ext/."""
import os
from pathlib import Path
import sys
import numpy as np, pandas as pd, h5py
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'validation/single_cell_cnv'))
import caller as K  # noqa: E402
AN = REPO / 'analyses/molecular_clusters_5_15_18_20261222'; OUT = AN / 'figure5_ext'; OUT.mkdir(exist_ok=True)
H5 = os.environ.get('SPECTRA_CNV_H5', 'raw/qc_approved_genomic_profiles.h5')
NEW = [5, 15, 18]
MARKERS = ['EpCAM', 'CD44', 'CD31', 'CD14', 'CD68', 'CD66b', 'CD3', 'CD45RA', 'CD61']   # as Fig. 5a
GRID_MB = 2.0
TRUE = lambda s: s.astype(str).str.lower().eq('true')


def tube_labels():
    T = pd.read_csv(os.environ.get('SPECTRA_SLIDE_TABLE', 'data/slides.csv'), dtype=str)
    T['tube'] = T.slide_id.str[:5]
    return T.groupby('tube').agg(patient=('canonical_patient_id', 'first'), category=('Category', 'first'), cancer=('cancer_type', 'first'))


def imc():
    tl = tube_labels(); rows = []
    for tag in ['newslides', 'earlier']:
        P = pd.read_csv(AN / f'imc_profiles_{tag}_private.csv', dtype={'slide_id': str})
        P = P[P.cluster.isin(NEW) & TRUE(P.pass_filters) & P.match.isin(['inside nucleus', 'inside expanded cell']) & TRUE(P.roi_usable)]
        for r in P.itertuples():
            t = tl.loc[r.slide_id[:5]]
            d = dict(cluster=int(r.cluster), source=tag, control=t.category == '0', cancer='Non-cancer control' if t.category == '0' else t.cancer, patient=t.patient)
            for m in MARKERS:
                v = getattr(r, f'{m}_pos', None)
                d[m] = np.nan if (v is None or pd.isna(v)) else float(v in (True, 'True'))
            rows.append(d)
    I = pd.DataFrame(rows)
    print('IMC', I.groupby('cluster').agg(cells=('patient', 'size'), patients=('patient', 'nunique'), controls=('control', 'sum')).to_dict('index'))
    I[['patient']].to_csv(OUT / '_imc_ext_patient_private.csv', index=False)   # private, consumed by imc_cancer_existing
    I.drop(columns='patient').to_csv(OUT / 'imc_cells_ext.csv', index=False)
    return I


def imc_cancer_existing():
    """Cancer type per row of the existing Fig. 5a IMC table (figure_data.per_cell order; checked against imc_cells.csv)."""
    import figure_data as FD
    num = pd.read_csv(FD.LEI / 'cluster_display_numbers.csv').set_index('cluster').number
    P = pd.read_csv(REPO / 'analyses/imc_linkage_20261111/imc_profiles_private.csv', dtype={'slide_id': str})
    P = P[P.slide_id.isin(FD.GOOD) & P.match.isin(['inside nucleus', 'inside expanded cell'])].assign(num=lambda d: d.cluster.map(num))
    P = P[P.num.isin(FD.CLUSTERS)]
    I = pd.read_csv(FD.OUT / 'imc_cells.csv'); assert len(P) == len(I) and (P.num.to_numpy() == I.cluster.to_numpy()).all()
    tl = tube_labels(); canc = ['Non-cancer control' if tl.loc[s_[:5]].category == '0' else tl.loc[s_[:5]].cancer for s_ in P.slide_id]
    assert (np.array([c == 'Non-cancer control' for c in canc]) == I.control.to_numpy()).all()
    # patient index (no identifiers), factorized jointly over the existing and added IMC cells so a patient has one index
    pe = [tl.loc[s_[:5]].patient for s_ in P.slide_id]
    X = pd.read_csv(OUT / 'imc_cells_ext.csv'); px = pd.read_csv(OUT / '_imc_ext_patient_private.csv').patient.tolist(); assert len(px) == len(X)
    idx = pd.factorize(pd.Series(pe + px))[0]
    pd.DataFrame(dict(cluster=I.cluster, cancer=canc, patient_index=idx[:len(pe)])).to_csv(OUT / 'imc_cells_existing_cancer.csv', index=False)
    X['patient_index'] = idx[len(pe):]; X.to_csv(OUT / 'imc_cells_ext.csv', index=False)
    print('IMC patients: existing', len(set(pe)), 'added', len(set(px)), 'total', idx.max() + 1)


def seq():
    S = pd.read_csv(AN / 'seq_cells_v2_private.csv', low_memory=False)
    keep = S.cluster.isin(NEW) & S.relation.isin(['model-input slide', 'same tube, other slide']) & (TRUE(S.model_input) | (TRUE(S.pass_filters) & TRUE(S.in_pool)))
    S = S[keep].copy()
    C = K.call_all()[['cell_name', 'profile_assay', 'profile_row', 'patient_id']]
    assert C.cell_name.is_unique and S.cell_name.is_unique
    S = S.merge(C, on='cell_name', how='left', validate='1:1'); assert S.profile_row.notna().all()
    S['cl_order'] = S.cluster.map({c: i for i, c in enumerate(NEW)})
    S = S.sort_values(['cl_order', 'key', 'altered_fraction'], ascending=[True, True, False])
    with h5py.File(H5, 'r') as f:
        ref = f['assays']['june_PE']['pos_cols'][:]
        chrom_len = {c: ref[ref[:, 0] == c, 1].max() for c in range(1, 23)}
        grid = [(c, s) for c in range(1, 23) for s in np.arange(0, chrom_len[c] + 1, GRID_MB * 1e6)]
        gc = np.array([g[0] for g in grid]); gs = np.array([g[1] for g in grid])
        M = np.full((len(S), len(grid)), np.nan, np.float32)
        for i, r in enumerate(S.itertuples()):
            g = f['assays'][r.profile_assay]; pos = g['pos_cols'][:]; sm = g['segment_mean'][int(r.profile_row)].astype(float)
            auto = pos[:, 0] <= 22; med = np.median(sm[auto]); lv = np.log2(np.clip(sm, 1e-3, None) / med)
            for c in range(1, 23):
                k = np.flatnonzero(pos[:, 0] == c); sel = gc == c
                j = np.clip(np.searchsorted(pos[k, 1], gs[sel], side='right') - 1, 0, len(k) - 1)
                M[i, sel] = lv[k[j]]
    pid = pd.factorize(S.key)[0]
    np.savez_compressed(OUT / 'cnv_matrix_ext.npz', M=M, chrom=gc, start=gs, cluster=S.cluster.to_numpy().astype(int), patient=pid,
                        altered=S.altered.astype(bool).to_numpy(), cancer=np.array(S.cancer_type.astype(str).tolist(), dtype='U40'),
                        relation=np.array(S.relation.tolist(), dtype='U40'), model_input=TRUE(S.model_input).to_numpy(), split=np.array(S.split.astype(str).tolist(), dtype='U8'))
    S[['cluster', 'relation', 'split', 'model_input', 'altered', 'altered_fraction', 'cancer_type']].assign(patient_index=pid).to_csv(OUT / 'sequenced_cells_ext.csv', index=False)
    print('SEQ', S.groupby('cluster').agg(cells=('key', 'size'), altered=('altered', 'sum'), patients=('key', 'nunique')).to_dict('index'), M.shape)


def thumbs(n_seq=3, n_imc=2):
    """thumbs_ext.npz/json: example images for clusters 5/15/18 with the Fig. 5 thumbnail rules (figure_data.thumbs):
    sequenced cells - cluster-majority call first, distinct patients, lowest noise; IMC cells - one per most frequent
    positive marker in the cluster, fewest other positives. 40x crop centred on the cell where a re-image exists (centring
    reference = the cell's four 10x channel means from the Blue tables; the local source parquet used originally was
   , values are identical), else 10x. Labels carry no identifiers."""
    import json
    from PIL import Image as PI
    import figure_data as FD
    out, meta = {}, []
    def img(slide, frame, x, y, ref4):
        a = FD.forty_centred(slide, frame, x, y, ref4, fixed_half=98)
        if a is not None:
            return a, '40x'
        b = FD.tenx(slide, frame, x, y)
        return (b, '10x') if b is not None else (None, None)
    def add(c, kind, label, im, mag):
        key = f'x{c}_{len(meta)}'; out[key] = np.asarray(PI.fromarray((im * 255).astype(np.uint8)).resize((128, 128), PI.LANCZOS))
        meta.append(dict(key=key, cluster=c, kind=kind, label=label, mag=mag, field_um=2 * 98 * .18 if mag == '40x' else 2 * 30 * .59))
    # sequenced
    S = pd.read_csv(AN / 'seq_cells_v2_private.csv', low_memory=False)
    keep = S.cluster.isin(NEW) & S.relation.isin(['model-input slide', 'same tube, other slide']) & (TRUE(S.model_input) | (TRUE(S.pass_filters) & TRUE(S.in_pool)))
    S = S[keep]
    for c in NEW:
        s = S[S.cluster == c].copy(); maj = s.altered.astype(bool).mean() >= .5
        s['_o'] = (s.altered.astype(bool) != maj).astype(int); used = set(); k = 0
        for r in s.sort_values(['_o', 'noise_sigma']).itertuples():
            if r.key in used or k >= n_seq:
                continue
            im, mag = img(str(r.slide_id), int(r.frame_id), int(r.x), int(r.y), [r.DAPI_mean, r.TRITC_mean, r.CY5_mean, r.FITC_mean])
            if im is None:
                continue
            add(c, 'WGS', 'Altered' if bool(r.altered) else 'Flat', im, mag); used.add(r.key); k += 1
    # IMC
    locs = pd.concat([pd.read_parquet(AN / 'imc_reg_linked_clustered_private.parquet', columns=['slide_id', 'roi', 'source_row', 'frame_id', 'x', 'y']),
                      pd.read_csv(AN / 'imc_linked_cells_v2_private.csv', dtype={'slide_id': str}, usecols=['slide_id', 'roi', 'source_row', 'frame_id', 'x', 'y'])]).drop_duplicates(['slide_id', 'source_row'])
    for tag in ['newslides', 'earlier']:
        P = pd.read_csv(AN / f'imc_profiles_{tag}_private.csv', dtype={'slide_id': str})
        P = P[P.cluster.isin(NEW) & TRUE(P.pass_filters) & P.match.isin(['inside nucleus', 'inside expanded cell']) & TRUE(P.roi_usable)]
        locs_t = P.merge(locs, on=['slide_id', 'source_row'], how='left', suffixes=('', '_l'))
        globals().setdefault('_IMC', []).append(locs_t)
    P = pd.concat(_IMC, ignore_index=True)
    pc = [f'{m}_pos' for m in MARKERS if f'{m}_pos' in P]
    P['_n'] = P[pc].isin([True, 'True']).sum(axis=1)
    for c in NEW:
        g = P[P.cluster == c]
        freq = g[pc].isin([True, 'True']).sum().sort_values(ascending=False)
        prefs = [m[:-4] for m, v in freq.items() if v > 0][:n_imc]; used = set()
        for m in prefs:
            for r in g[g[f'{m}_pos'].isin([True, 'True'])].sort_values('_n').itertuples():
                if (r.slide_id, r.source_row) in used:
                    continue
                im, mag = img(r.slide_id, int(r.frame_id), int(r.x), int(r.y), [r.IF_DAPI, r.IF_CK, r.IF_CD45_CD31, r.IF_VIM])
                if im is None:
                    continue
                lab = ' '.join(f'{mm}+' for mm in MARKERS if getattr(r, f'{mm}_pos', None) in (True, 'True')) or 'No marker'
                add(c, 'IMC', lab, im, mag); used.add((r.slide_id, r.source_row)); break
    np.savez_compressed(OUT / 'thumbs_ext.npz', **out); (OUT / 'thumbs_ext.json').write_text(json.dumps(meta))
    print(pd.DataFrame(meta).to_string(index=False))


if __name__ == '__main__':
    sys.path.insert(0, str(REPO / 'validation/single_cell_cnv'))
    imc(); imc_cancer_existing(); seq()
    if 'thumbs' in sys.argv[1:]:   # replaced by fig5_thumbs_centred.py (thumbs_all)
        thumbs()
