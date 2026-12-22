"""Figure 5 example images, re-centred on the cell of interest.

Previous rule (figure_data.forty_centred): pick the bright 40x object whose channel profile best matches the cell's 10x
means - can choose a neighbour. New rule: template-match the cell's own 10x image patch (4 channels, 0.59 um/px, centred
on the event coordinates) against the 40x field downsampled to 10x scale (0.18 um/px x 0.305), searching orientations
0/180 deg (x mirror), within 60 um of the 40x field centre; crop a fixed 35-um field on the matched position, with the
original 40x display processing (cell_ext gains + top-hat, Fig. 3 colours, 99.7th-percentile scaling). Cells without a 40x
re-image use the 10x crop centred on the event coordinates (unchanged). Same cells as before for clusters 20, 21, 17, 10,
16 (selection replayed from figure_data.thumbs) and 5, 15, 18 (fig5_data_ext.thumbs).
Outputs: analyses/molecular_clusters_5_15_18_20261222/figure5_ext/thumbs_all.npz/.json (no identifiers),
thumb_centring_review_private.png and thumb_centring_private.csv."""
from pathlib import Path
import sys, os, json
from collections import defaultdict
import numpy as np, pandas as pd, cv2
from PIL import Image
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'validation/single_cell_cnv')); sys.path.insert(0, str(REPO / 'imaging/cell_images')); sys.path.insert(0, str(REPO / 'validation/imc'))
import figure_data as FD  # noqa: E402
from cell_ext_display import preprocess_frame, rgb  # noqa: E402
from register import if_frame  # noqa: E402
AN = REPO / 'analyses/molecular_clusters_5_15_18_20261222'; OUT = AN / 'figure5_ext'
S10, S40 = .59, .18; F = S40 / S10
TRUE = lambda s: s.astype(str).str.lower().eq('true')
MARKERS = FD.MARKERS


def forty_frame(slide, frame, x, y):
    p = Path(os.environ.get('SPECTRA_40X_ROOT', 'raw/40x')) / slide / 'ClientBin/40x'
    if not p.is_dir():
        return None
    files = defaultdict(set)
    for f in os.listdir(p):
        m = FD.PAT.fullmatch(f)
        if m:
            files[tuple(map(int, m.groups()[:4]))].add(m.group(5).upper())
    hits = [h for h, ch in files.items() if h[1] == frame and abs(h[2] - x) <= 10 and abs(h[3] - y) <= 10 and len(ch) == 4]
    if len(hits) != 1:
        return None
    acq = '-'.join(map(str, hits[0])); arrs, bits = [], []
    for c in ['DAPI', 'TRITC', 'CY5', 'FITC']:
        with Image.open(p / f'{acq}-{c}.tif') as im:
            arrs.append(np.array(im).astype(np.uint16)); bits.append(int(im.tag_v2[258][0]))
    return preprocess_frame(np.stack(arrs, -1), [65535 / (2 ** b - 1) for b in bits])   # raw orientation


def norm(a):
    a = np.log1p(np.clip(a.astype(np.float32), 0, None)); a = cv2.GaussianBlur(a, (0, 0), 1.0)
    return (a - a.mean()) / (a.std() + 1e-6)


ALT = {r['slide_id']: r['images_path'] for r in json.loads((AN / 'raw10x_paths_from_db.json').read_text())} if (AN / 'raw10x_paths_from_db.json').exists() else {}


def tenx_frame(slide, frame, ch):
    """Raw 10x tile: the audited csidata acquisition, else the archive path the lab database (read-only account) gives."""
    try:
        return if_frame(slide, frame, ch)
    except ValueError:
        raw = Path(ALT[slide]); off = [0, 2304, 4608, 9216][ch]
        p = next(raw / f'Tile{frame + off:06d}.{e}' for e in ['tif', 'jpg'] if (raw / f'Tile{frame + off:06d}.{e}').is_file())
        return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)


def tenx(slide, frame, x, y, hw=30):
    """figure_data.tenx with the archive fallback for the raw tile."""
    try:
        im = np.stack([tenx_frame(slide, frame, ch) for ch in range(4)], -1)
    except Exception:
        return None
    c = np.pad(im, ((hw, hw), (hw, hw), (0, 0)))[y:y + 2 * hw, x:x + 2 * hw] / (np.percentile(im.reshape(-1, 4), 99.9, axis=0) + 1e-6)
    q = np.clip(c, 0, 1); return np.clip(np.dstack([q[..., 1] + q[..., 3], q[..., 2] + q[..., 3], q[..., 0] + q[..., 3]]), 0, 1)


def locate(d40, slide, frame, x, y, r10=14, search_um=60):
    """Centre (row, col) of the cell in the 40x frame, orientation, and match score."""
    ten = np.stack([tenx_frame(slide, frame, ch) for ch in range(4)], -1)
    pad = np.pad(ten, ((r10, r10), (r10, r10), (0, 0)))
    patch = pad[y:y + 2 * r10 + 1, x:x + 2 * r10 + 1]
    best = None
    for name, d in [('rot180', d40[::-1, ::-1]), ('none', d40), ('flipx', d40[:, ::-1]), ('flipy', d40[::-1])]:
        small = cv2.resize(d.astype(np.float32), None, fx=F, fy=F, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]; cy, cx = h // 2, w // 2; R = int(search_um / S10)
        y0, x0 = max(cy - R - r10, 0), max(cx - R - r10, 0); win = small[y0:cy + R + r10 + 1, x0:cx + R + r10 + 1]
        sc = sum(cv2.matchTemplate(norm(win[..., k]), norm(patch[..., k]), cv2.TM_CCOEFF_NORMED) for k in range(4)) / 4
        j = np.unravel_index(np.argmax(sc), sc.shape); s = float(sc[j])
        if best is None or s > best[0]:
            best = (s, name, (y0 + j[0] + r10) / F, (x0 + j[1] + r10) / F)
    return best


def nearest_object(d):
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    sm = ndi.gaussian_filter(np.log1p(d.astype(np.float32)).sum(-1), 3); lab, n = ndi.label(sm > threshold_otsu(sm))
    c0 = np.array(d.shape[:2]) / 2; best = (1e9, c0[0], c0[1])
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 300:
            continue
        cy, cx = ndi.center_of_mass(m); dd = np.hypot(cy - c0[0], cx - c0[1])
        if dd < best[0]:
            best = (dd, cy, cx)
    return best[1], best[2]


def crop40(d40, orient, cy, cx, half=98, size=128):
    d = {'rot180': d40[::-1, ::-1], 'none': d40, 'flipx': d40[:, ::-1], 'flipy': d40[::-1]}[orient]
    cy = int(np.clip(round(cy), half, d.shape[0] - half)); cx = int(np.clip(round(cx), half, d.shape[1] - half))
    im = rgb(d[cy - half:cy + half, cx - half:cx + half].astype(np.uint16)).astype(np.float32)
    im = np.clip(im / (np.percentile(im, 99.7) + 1e-6), 0, 1)
    return np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)) / 255.0


def picks():
    """Same cells as the current Figure 5 thumbnails."""
    out = []
    num = pd.read_csv(FD.LEI / 'cluster_display_numbers.csv').set_index('cluster').number
    # existing clusters (replay of figure_data.thumbs, n_seq=3, n_imc=0)
    T = pd.read_csv(REPO / 'analyses/cnv_attribution_20261112/test_sequenced_cells_private.csv', dtype={'slide_id': str}); S = T[T.mass90 == True]
    for c in FD.CLUSTERS:
        s = S[S.display_cluster == c]; maj = s.altered.mean() >= .5; used = set()
        for r in s[s.altered == maj].sort_values('noise_sigma').itertuples():
            if r.donor_id in used or len(used) >= 3:
                continue
            out.append(dict(cluster=c, kind='WGS', label='Altered' if r.altered else 'Flat', slide=r.slide_id, frame=int(r.frame_id), x=int(r.x), y=int(r.y))); used.add(r.donor_id)
    P = pd.read_csv(REPO / 'analyses/imc_linkage_20261111/imc_profiles_private.csv', dtype={'slide_id': str})
    P = P[P.slide_id.isin(FD.GOOD) & P.match.isin(['inside nucleus', 'inside expanded cell'])].assign(num=lambda d: d.cluster.map(num))
    L = pd.concat([pd.read_parquet(p, columns=['roi', 'source_row', 'frame_id', 'x', 'y']) for p in (REPO / 'analyses/imc_linkage_20261111').glob('linked_cells*_private.parquet')]).drop_duplicates(['roi', 'source_row'])
    P = P.merge(L, on=['roi', 'source_row'], how='left')
    for c in FD.CLUSTERS:
        g = P[P.num == c].copy()
        if not len(g):
            continue
        g['_n'] = g[[f'{m}_pos' for m in MARKERS if f'{m}_pos' in g]].isin([True, 'True']).sum(axis=1)
        for want in FD.IMC_PREF[c]:
            h = g[g[f'{want}_pos'].isin([True, 'True'])].sort_values('_n') if f'{want}_pos' in g else g.iloc[:0]
            for r in h.itertuples():
                lab = ' '.join(f'{m}+' for m in MARKERS if getattr(r, f'{m}_pos', None) in (True, 'True')) or 'No marker'
                out.append(dict(cluster=c, kind='IMC', label=lab, slide=r.slide_id, frame=int(r.frame_id), x=int(r.x), y=int(r.y))); break
    # added clusters (replay of fig5_data_ext.thumbs)
    S = pd.read_csv(AN / 'seq_cells_v2_private.csv', low_memory=False)
    S = S[S.cluster.isin([5, 15, 18]) & S.relation.isin(['model-input slide', 'same tube, other slide']) & (TRUE(S.model_input) | (TRUE(S.pass_filters) & TRUE(S.in_pool)))]
    for c in [5, 15, 18]:
        s = S[S.cluster == c].copy(); maj = s.altered.astype(bool).mean() >= .5
        s['_o'] = (s.altered.astype(bool) != maj).astype(int); used = set()
        for r in s.sort_values(['_o', 'noise_sigma']).itertuples():
            if r.key in used or len(used) >= 3:
                continue
            out.append(dict(cluster=c, kind='WGS', label='Altered' if bool(r.altered) else 'Flat', slide=str(r.slide_id), frame=int(r.frame_id), x=int(r.x), y=int(r.y))); used.add(r.key)
    old = json.loads((OUT / 'thumbs_ext.json').read_text())
    locs = pd.concat([pd.read_parquet(AN / 'imc_reg_linked_clustered_private.parquet', columns=['slide_id', 'source_row', 'frame_id', 'x', 'y']),
                      pd.read_csv(AN / 'imc_linked_cells_v2_private.csv', dtype={'slide_id': str}, usecols=['slide_id', 'source_row', 'frame_id', 'x', 'y'])]).drop_duplicates(['slide_id', 'source_row'])
    Pn = pd.concat([pd.read_csv(AN / f'imc_profiles_{t}_private.csv', dtype={'slide_id': str}) for t in ['newslides', 'earlier']], ignore_index=True)
    Pn = Pn[Pn.cluster.isin([5, 15, 18]) & TRUE(Pn.pass_filters) & Pn.match.isin(['inside nucleus', 'inside expanded cell']) & TRUE(Pn.roi_usable)].merge(locs, on=['slide_id', 'source_row'], how='left')
    pc = [f'{m}_pos' for m in MARKERS if f'{m}_pos' in Pn]; Pn['_n'] = Pn[pc].isin([True, 'True']).sum(axis=1)
    for c in [5, 15, 18]:
        g = Pn[Pn.cluster == c]; freq = g[pc].isin([True, 'True']).sum().sort_values(ascending=False); used = set()
        for m in [m[:-4] for m, v in freq.items() if v > 0][:2]:
            for r in g[g[f'{m}_pos'].isin([True, 'True'])].sort_values('_n').itertuples():
                if (r.slide_id, r.source_row) in used:
                    continue
                lab = ' '.join(f'{mm}+' for mm in MARKERS if getattr(r, f'{mm}_pos', None) in (True, 'True')) or 'No marker'
                out.append(dict(cluster=c, kind='IMC', label=lab, slide=r.slide_id, frame=int(r.frame_id), x=int(r.x), y=int(r.y))); used.add((r.slide_id, r.source_row)); break
    return pd.DataFrame(out)


def main():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    K = picks(); old = {}
    for d, j in [(FD.OUT, 'thumbs'), (OUT, 'thumbs_ext')]:
        z = np.load(d / f'{j}.npz'); meta = json.loads((d / f'{j}.json').read_text())
        for m in meta:
            old.setdefault((m['cluster'], m['kind']), []).append(z[m['key']])
    imgs, meta, rows = {}, [], []
    for i, r in K.iterrows():
        d40 = forty_frame(r.slide, r.frame, r.x, r.y)
        if d40 is not None:
            try:
                s, orient, cy, cx = locate(d40, r.slide, r.frame, r.x, r.y)
            except (ValueError, StopIteration, OSError):   # no raw 10x frame: nearest object to the 40x field centre (re-images are acquired centred on the event)
                s, orient = np.nan, 'rot180'; cy, cx = nearest_object(d40[::-1, ::-1])
            im, mag = crop40(d40, orient, cy, cx), '40x'
            off = float(np.hypot(cy - (d40.shape[0] if orient in ('rot180', 'flipy') else 0) * 0 - d40.shape[0] / 2, cx - d40.shape[1] / 2) * S40)
        else:
            im, mag, s, orient, off = tenx(r.slide, r.frame, r.x, r.y), '10x', np.nan, '', np.nan
        key = f'k{i}'; imgs[key] = (np.asarray(im) * 255).astype(np.uint8) if np.asarray(im).max() <= 1 else np.asarray(im)
        if imgs[key].shape[0] != 128:
            imgs[key] = np.asarray(Image.fromarray(imgs[key]).resize((128, 128), Image.LANCZOS))
        meta.append(dict(key=key, cluster=int(r.cluster), kind=r.kind, label=r.label, mag=mag, field_um=2 * 98 * .18 if mag == '40x' else 2 * 30 * .59))
        rows.append(dict(**r.to_dict(), mag=mag, match_score=s, orientation=orient, offset_from_40x_centre_um=off))
        print(r.cluster, r.kind, mag, orient, None if s != s else round(s, 2), None if off != off else round(off, 1), flush=True)
    R = pd.DataFrame(rows); R.to_csv(AN / 'thumb_centring_private.csv', index=False)
    np.savez_compressed(OUT / 'thumbs_all.npz', **imgs); (OUT / 'thumbs_all.json').write_text(json.dumps(meta))
    # review sheet: previous thumbnail | re-centred thumbnail | 10x patch
    n = len(K); fig, ax = plt.subplots(n, 3, figsize=(4.5, 1.5 * n))
    cnt = defaultdict(int)
    for i, (m, r) in enumerate(zip(meta, rows)):
        k = (m['cluster'], m['kind']); prev = old.get(k, [None] * 9)[cnt[k]] if cnt[k] < len(old.get(k, [])) else None; cnt[k] += 1
        ten = tenx(r['slide'], r['frame'], r['x'], r['y'], hw=20)
        for j, (a, im) in enumerate(zip(ax[i], [prev, imgs[m['key']], ten])):
            if im is not None:
                a.imshow(im)
            a.axhline((im.shape[0] if im is not None else 1) / 2, color='y', lw=.3); a.axvline((im.shape[1] if im is not None else 1) / 2, color='y', lw=.3)
            a.set_xticks([]); a.set_yticks([])
        ax[i, 0].set_ylabel(f"{m['cluster']} {m['kind']}\n{r['mag']} s={r['match_score']:.2f}" if r['mag'] == '40x' else f"{m['cluster']} {m['kind']} 10x", fontsize=6)
    ax[0, 0].set_title('previous', fontsize=7); ax[0, 1].set_title('re-centred', fontsize=7); ax[0, 2].set_title('10x at event', fontsize=7)
    fig.tight_layout(); fig.savefig(AN / 'thumb_centring_review_private.png', dpi=110); print('sheet saved')


if __name__ == '__main__':
    main()
