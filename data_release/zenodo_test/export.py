"""Public data release, held-out test slides only.

For every one of the 1,686 test-split slides: all (up to) 10,000 rare-event candidates with
  - BLUE v2 embedding (`features`, 512 float32),
  - the scores needed to reproduce SPECTRA's input filtering: image-quality junk score, leukocyte score (wbcclass) and the
    four channel means, plus the resulting `model_input` flag,
  - cell location and morphology from the source table (frame, cell, x, y, area, eccentricity, outlier score),
  - frozen BLUE v2 cell type (argmax) and the reference-distance call used in the paper (Unclassified when outside the
    class's 95th-percentile reference distance; baselines/ctc_distance),
  - SPECTRA AttnLRP attribution (locked three-seed ensemble; attribution/atlas) for the
    model-input cells of the 757 primary-analysis test patients' primary slides (NaN elsewhere),
and a 75 x 75 pixel 10x crop (4 channels, uint16, centred on the cell centroid) for every model-input cell, cut read-only from the raw scanner tiles. No patient identifiers.

    python export.py slides [workers]   # per-slide work files (resumable)
    python export.py pack               # shard HDF5 files + tables
    python export.py validate           # re-read the release and check it against its sources
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import gzip, hashlib, importlib.util, io, json, sys, time, traceback
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('SPECTRA_RELEASE_DIR', Path.home() / 'Documents/SPECTRA_zenodo_test_20261130'))   # local disk
WORK = OUT / 'work'
MAIN = REPO / 'runs/paper_regeneration_20261109_v1a'
INV = MAIN / 'cohort/local_cache_inventory.csv'
POP = REPO / 'cohort/reference_policy/all_population_slides.csv'
BLUE = REPO / 'runs/bluev2_ctc_comparison_20261110_v1b'
DIST = REPO / 'runs/bluev2_ctc_distance_20261123/slides'
DIST_SUMMARY = REPO / 'analyses/bluev2_ctc_distance_20261123/summary.json'
REF = REPO / 'analyses/bluev2_ctc_distance_20261123/reference'
ATTR = REPO / 'runs/figure3_locked6_attribution_20261111/all_cells.parquet'
SOURCE_SHA = Path.home() / 'Documents/spectra_data/storage/deleted_source_parquet_20261123_sha256.csv.gz'   # local path -> mount copy
QC_LIMIT = .46509784932900855
CLASSES = ['Large Nuclei', 'imCTCs', 'CTCs', 'pcCTCs', 'CECs', 'Megakaryocytes', 'Fibroblasts', 'Lymph', 'Gran', 'Mono']
UNC, K, CROP = 10, 10, 75
CHANNELS = ['DAPI', 'TRITC', 'CY5', 'FITC']           # tile order; = DAPI, pan-cytokeratin, CD45/CD31, vimentin
SRC_COLS = ['frame_id', 'cell_id', 'x', 'y', 'area', 'eccentricity', 'DAPI_mean', 'TRITC_mean', 'CY5_mean', 'FITC_mean', 'wbcclass', 'outlier_score']
SLIDES_PER_SHARD = 100
ROLE = {'Cancer': 'cancer', 'Healthy reference': 'reference_control', 'Non-cancer pancreatic workup, included in primary reference': 'reference_control',
        'Lung diagnostic workup, separate comparison': 'lung_workup_control', 'BRCA-mutant breast risk, separate comparison': 'brca_carrier_control'}
sys.dont_write_bytecode = True


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def slides_table():
    """Test slides only: slide -> cancer type, population, primary group; patient-level SPECTRA score on primary slides."""
    p = pd.read_csv(POP, dtype=str, low_memory=False)
    s = pd.DataFrame(dict(slide_id=p.slide_id, tube_id=p.slide_id.str[:5], cancer_type=p.cancer_types, split=p.split,
                          primary_group=p.primary_evaluation == 'True', population=p.control_population.map(ROLE), donor_id=p.donor_id))
    s = s[s.split == 'test'].drop(columns='split')
    assert s.slide_id.is_unique and s.population.notna().all() and ((s.cancer_type == 'Control') == (s.population != 'cancer')).all()
    sys.path.insert(0, str(REPO / 'figures/code')); import sx
    s = sx.reporting_types(s, col='cancer_type')   # paper's reporting labels: LMD under Breast, LPL separate
    pred = sx.primary_predictions()[['donor_id', 'score', 'probability']]          # locked ensemble, 713 cancers + 44 reference controls
    man = pd.read_csv(MAIN / 'cohort/all_groups.csv', dtype={'slide_id': str})
    prim = man[man.primary_evaluation][['slide_id', 'donor_id']].merge(pred, on='donor_id')
    s = s.merge(prim[['slide_id', 'score', 'probability']].rename(columns={'score': 'spectra_patient_logodds', 'probability': 'spectra_patient_output'}),
                on='slide_id', how='left', validate='one_to_one')
    assert s.spectra_patient_logodds.notna().sum() == len(prim) and set(prim.slide_id) <= set(s.slide_id)
    return s.sort_values('slide_id').reset_index(drop=True)


class Context:
    """Frozen classifier, reference space and lookups, loaded once per worker."""

    def __init__(self):
        from sklearn.decomposition import PCA
        spec = importlib.util.spec_from_file_location('bluev2', BLUE / 'package/Phenotyping.py')
        self.ph = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.ph)
        self.model = self.ph.load_model(BLUE / 'package/BLUEV2_LR_weights.npz'); assert self.model['class_names'].tolist() == CLASSES
        Zr = np.load(REF / 'reference_z512.npy'); self.yr = np.load(REF / 'reference_labels.npy')
        self.pca = PCA(50, random_state=17).fit(self.std(Zr)); self.Pr = self.pca.transform(self.std(Zr)).astype(np.float32)
        self.rn2 = (self.Pr ** 2).sum(1)
        self.T95 = np.array(json.load(open(DIST_SUMMARY))['thresholds_95'], np.float32)
        self.inv = pd.read_csv(INV, dtype=str).set_index('slide_id')
        m = pd.read_csv(SOURCE_SHA); self.mount = dict(zip(m.local, m.remote_match)); self.mount_sha = dict(zip(m.local, m.sha256))
        self.receipt = json.load(open(MAIN / 'data/cache_receipt.json'))['slides']
        sys.path.insert(0, str(REPO / 'imaging/cell_images')); import render_pancreatic_model_comparison as ex; self.ex = ex

    def std(self, z):
        return (np.asarray(z, np.float64) - self.model['scaler_mean']) / self.model['scaler_scale']

    def knn(self, Q, cls):
        out = np.empty(len(Q), np.float32)
        for c in np.unique(cls):
            qi = np.flatnonzero(cls == c); R = self.Pr[self.yr == c]; r2 = self.rn2[self.yr == c]
            for s in range(0, len(qi), 4096):
                q = Q[qi[s:s + 4096]]
                d2 = np.maximum((q ** 2).sum(1)[:, None] + r2[None] - 2 * q @ R.T, 0)
                out[qi[s:s + 4096]] = np.sqrt(np.sort(np.partition(d2, K - 1, axis=1)[:, :K], 1)).mean(1)
        return out


CTX = None
ATTR_BY_SLIDE = None


def crops(ctx, slide, src, rows):
    """75x75 uint16 crops (DAPI, TRITC, CY5, FITC) for source rows `rows`, read-only from the raw tiles."""
    from slideutils.utils.frame import Frame
    ev = src.iloc[rows][['frame_id', 'cell_id', 'x', 'y']].copy(); ev['k'] = np.arange(len(rows)); ev = ev.reset_index(drop=True)
    img = np.zeros((len(rows), CROP, CROP, 4), np.uint16); ok = np.zeros(len(rows), bool); missing = []
    try:
        raw = acquisition(ctx, slide, int(ev.frame_id.iloc[0]), sorted(ev.frame_id.astype(int).unique()))
    except Exception as e:
        return img, ok, [dict(reason=f'acquisition: {e!r}')], None
    for fid, g in ev.groupby('frame_id', sort=True):
        try:
            paths = []
            for off in (0, 2304, 4608, 9216):
                n = int(fid) + off
                p = next((raw / f'Tile{n:06d}.{e}' for e in ('tif', 'jpg') if (raw / f'Tile{n:06d}.{e}').is_file()), None)
                if p is None:
                    raise FileNotFoundError(f'tile {n}')
                paths.append(str(p))
            fr = Frame(int(fid), CHANNELS, paths); fr.readImage()
            c, _ = fr.extract_crops(g.reset_index(drop=True), CROP)
            np.testing.assert_array_equal(c[:, CROP // 2, CROP // 2], fr.image[g.y.astype(int).to_numpy(), g.x.astype(int).to_numpy()])
            img[g.k.to_numpy()] = c; ok[g.k.to_numpy()] = True
        except Exception as e:
            missing.append(dict(frame_id=int(fid), cells=len(g), reason=repr(e)))
    return img, ok, missing, str(raw)


ARCHIVES = [Path(p) for p in os.environ.get('SPECTRA_10X_ARCHIVES', '').split(os.pathsep) if p]   # older scans (read-only)


def case_alias(slide, frames):
    """The csidata mount shows the same scan under OncoScope/ and Oncoscope/. The figure lookup refuses when the two
    copies cannot be compared on slideinfo.txt (absent in both for 030677). Accept only if both copies list the same
    files and every tile file this slide's crops need (all frames, four channels, .tags included) is byte-identical."""
    cands = sorted({c.resolve() for r in ('OncoScope', 'Oncoscope') for c in Path(os.environ.get('SPECTRA_10X_ROOT', 'raw/10x'), r, f'tubeID_{slide[:5]}').glob(f'*/slideID_{slide}/bzScanner/proc')})
    if len(cands) != 2 or str(cands[0]).casefold() != str(cands[1]).casefold():
        raise ValueError(f'case aliases unresolved for {slide}: {cands}')
    a, b = cands
    if sorted(x.name for x in a.iterdir()) != sorted(x.name for x in b.iterdir()):
        raise ValueError(f'case aliases list different files: {slide}')
    n = 0
    for f in frames:
        for o in (0, 2304, 4608, 9216):
            for e in ('tif', 'jpg', 'tags'):
                if (a / f'Tile{f + o:06d}.{e}').is_file():
                    n += 1
                    if sha(a / f'Tile{f + o:06d}.{e}') != sha(b / f'Tile{f + o:06d}.{e}'):
                        raise ValueError(f'case aliases differ at Tile{f + o:06d}.{e}: {slide}')
    assert n >= 4 * len(frames), slide
    return a


def acquisition(ctx, slide, frame, frames=None):
    """Raw scan folder: the raw image store (authenticated lookup used for the figures), else the older OncoScope archives."""
    try:
        return ctx.ex.acquisition(slide, frame)
    except ValueError as e:
        if str(e).startswith('Case-spelling acquisition aliases differ') and frames is not None:
            return case_alias(slide, frames)
        if not str(e).endswith('{}'):
            raise
    for root in ARCHIVES:
        tube = root / f'tubeID_{slide[:5]}'
        cands = sorted(tube.glob(f'*/slideID_{slide}/bzScanner/proc')) if tube.is_dir() else []
        cands = [c for c in cands if any((c / f'Tile{frame + o:06d}.{x}').is_file() for o in (0,) for x in ('tif', 'jpg'))]
        if len(cands) > 1:
            raise ValueError(f'ambiguous acquisitions for {slide}: {cands}')
        if cands:
            return cands[0]
    raise FileNotFoundError(f'no raw scan found for {slide}')


def process(slide):
    import h5py
    global CTX, ATTR_BY_SLIDE
    dst = WORK / f'{slide}.h5'; rec_path = WORK / f'{slide}.json'
    if rec_path.exists():
        return json.loads(rec_path.read_text())
    try:
        if CTX is None:
            CTX = Context()
            a = pd.read_parquet(ATTR, columns=['slide_id', 'source_row', 'relevance', 'logit_relevance', 'mass90'])
            ATTR_BY_SLIDE = {s: g for s, g in a.groupby('slide_id')}
        ctx = CTX; row = ctx.inv.loc[slide]; t0 = time.time()
        # source table from the read-only mount copy, authenticated against the frozen inventory
        mpath = ctx.mount[row.source]; b = Path(mpath).read_bytes()
        assert sha_bytes(b) == row.source_sha256 == ctx.mount_sha[row.source], slide
        src = pd.read_parquet(io.BytesIO(b), columns=SRC_COLS)
        raw_b = Path(row.raw_cache).read_bytes(); qc_b = Path(row.qc_cache).read_bytes()
        assert sha_bytes(raw_b) == row.raw_sha256 and sha_bytes(qc_b) == row.qc_sha256, slide
        z = np.load(io.BytesIO(raw_b)); qc = np.load(io.BytesIO(qc_b)); n = len(z)
        assert z.shape == (n, 512) and z.dtype == np.float32 and qc.shape == (n,) and len(src) == n and 0 < n <= 10000
        if int(row.source_sha256[:8], 16) % 20 == 0:   # embeddings equal the source table's z columns (spot check)
            zz = pd.read_parquet(io.BytesIO(b), columns=[f'z{j}' for j in range(512)]).to_numpy(np.float32); np.testing.assert_array_equal(zz, z)
        wbc = src.wbcclass.to_numpy(np.float32)
        mi = (qc <= QC_LIMIT) & (wbc < .9) & (src[['TRITC_mean', 'FITC_mean', 'CY5_mean']].to_numpy() >= 5000).any(1)
        idx = np.load(ctx.receipt[slide]['indices']); np.testing.assert_array_equal(np.flatnonzero(mi), np.sort(idx))   # SPECTRA's inputs
        arg = ctx.ph.predict_probabilities(z, ctx.model).argmax(1).astype(np.int8)
        prev = np.load(BLUE / 'slides' / slide / 'classes.npz')['class_id']; np.testing.assert_array_equal(prev[mi], arg[mi])
        dist = ctx.knn(ctx.pca.transform(ctx.std(z)).astype(np.float32), arg)
        call = np.where(dist <= ctx.T95[arg], arg, UNC).astype(np.int8)
        d = np.load(DIST / f'{slide}.npz')   # paper's distance-rule run (model inputs): same calls
        np.testing.assert_array_equal(d['source_row'], idx); np.testing.assert_array_equal(d['argmax'], arg[idx])
        np.testing.assert_allclose(d['distance'], dist[idx], rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(np.where(d['distance'] <= ctx.T95[d['argmax']], d['argmax'], UNC), call[idx])
        rel = np.full(n, np.nan, np.float32); lrel = np.full(n, np.nan, np.float32); m90 = np.zeros(n, bool)
        g = ATTR_BY_SLIDE.get(slide)
        if g is not None:
            assert np.array_equal(np.sort(g.source_row.to_numpy()), np.flatnonzero(mi)), slide   # every model input attributed
            r_ = g.source_row.to_numpy(); rel[r_] = g.relevance; lrel[r_] = g.logit_relevance; m90[r_] = g.mass90
        rows = np.flatnonzero(mi)
        img, ok, missing, raw_path = crops(ctx, slide, src, rows) if len(rows) else (np.zeros((0, CROP, CROP, 4), np.uint16), np.zeros(0, bool), [], None)
        image_index = np.full(n, -1, np.int32); keep = rows[ok]; image_index[keep] = np.arange(len(keep))
        with h5py.File(WORK / f'{slide}.partial.h5', 'w') as h:
            for c in SRC_COLS:
                h[f'cells/{c}'] = src[c].to_numpy()
            for k, v in dict(junk_score=qc.astype(np.float32), model_input=mi, cell_type_argmax=arg, cell_type=call, class_distance=dist,
                             spectra_attribution=rel, spectra_attribution_logit=lrel, spectra_mass90=m90, image_index=image_index).items():
                h[f'cells/{k}'] = v
            h.create_dataset('features', data=z, compression='gzip', compression_opts=4, shuffle=True, chunks=(min(n, 1024), 512))
            if ok.any():
                h.create_dataset('images', data=img[ok], compression='gzip', compression_opts=4, shuffle=True, chunks=(min(64, int(ok.sum())), CROP, CROP, 4))
            else:
                h.create_dataset('images', shape=(0, CROP, CROP, 4), dtype=np.uint16)
        (WORK / f'{slide}.partial.h5').replace(dst)
        r = dict(slide_id=slide, raw_scan=raw_path, cells=int(n), model_input=int(mi.sum()), imaged=int(ok.sum()), attributed=g is not None,
                 frames=int(src.frame_id.iloc[rows].nunique()) if len(rows) else 0, missing=missing, seconds=round(time.time() - t0, 1),
                 bytes=dst.stat().st_size)
    except Exception as e:
        r = dict(slide_id=slide, error=repr(e), traceback=traceback.format_exc()); (WORK / f'{slide}.error.json').write_text(json.dumps(r)); return r
    rec_path.write_text(json.dumps(r)); return r


def run_slides(workers):
    from multiprocessing import Pool
    WORK.mkdir(parents=True, exist_ok=True)
    s = slides_table(); ids = s.slide_id.tolist()
    if len(sys.argv) > 3:
        ids = Path(sys.argv[3]).read_text().split() if Path(sys.argv[3]).is_file() else ids[:int(sys.argv[3])]   # pilot
    done = 0
    with Pool(workers, maxtasksperchild=50) as pool:
        for r in pool.imap_unordered(process, ids):
            done += 1
            print(done, '/', len(ids), r['slide_id'], 'ERROR ' + r['error'] if 'error' in r else
                  f"{r['model_input']} inputs, {r['imaged']} imaged, {r['frames']} frames, {r['seconds']} s", flush=True)


def pack():
    import h5py
    s = slides_table(); recs = {}
    for sid in s.slide_id:
        p = WORK / f'{sid}.json'; assert p.exists(), f'missing work file {sid}'
        recs[sid] = json.loads(p.read_text())
    s['cells'] = s.slide_id.map(lambda k: recs[k]['cells']); s['model_input_cells'] = s.slide_id.map(lambda k: recs[k]['model_input'])
    s['imaged_cells'] = s.slide_id.map(lambda k: recs[k]['imaged'])
    s['shard'] = [f'spectra_test_{i // SLIDES_PER_SHARD:02d}.h5' for i in range(len(s))]
    attrs = dict(description='SPECTRA held-out test slides: rare-event candidates, filter scores, BLUE v2 embeddings, cell types, SPECTRA attribution and 10x crops of model-input cells',
                 image_channels=json.dumps(['DAPI', 'pan-cytokeratin (TRITC)', 'CD45/CD31 (CY5)', 'vimentin (FITC)']), image_size_px=CROP, um_per_px=.59,
                 image_note='75 x 75 pixel crop of the raw 10x frame centred on the cell centroid (x, y), zero-padded at frame edges; raw 16-bit intensities',
                 cell_types=json.dumps(CLASSES + ['Unclassified']), unclassified_id=UNC,
                 model_input_rule=f'junk_score <= {QC_LIMIT} and wbcclass < 0.9 and max(TRITC_mean, FITC_mean, CY5_mean) >= 5000')
    for shard, part in s.groupby('shard', sort=True):
        dst = OUT / shard; tmp = dst.with_suffix('.partial')
        with h5py.File(tmp, 'w') as H:
            H.attrs.update(attrs)
            files = [h5py.File(WORK / f'{k}.h5', 'r') for k in part.slide_id]
            N = sum(len(f['features']) for f in files); M = sum(len(f['images']) for f in files)
            cols = list(files[0]['cells'].keys())
            for c in cols:
                H.create_dataset(f'cells/{c}', shape=(N,), dtype=files[0]['cells'][c].dtype, compression='gzip', compression_opts=4, shuffle=True, chunks=(min(N, 65536),))
            H.create_dataset('cells/slide_id', shape=(N,), dtype='S8', compression='gzip', chunks=(min(N, 65536),))
            H.create_dataset('features', shape=(N, 512), dtype=np.float32, compression='gzip', compression_opts=4, shuffle=True, chunks=(1024, 512))
            H.create_dataset('images', shape=(M, CROP, CROP, 4), dtype=np.uint16, compression='gzip', compression_opts=4, shuffle=True, chunks=(64, CROP, CROP, 4))
            H.create_dataset('images_cell_row', shape=(M,), dtype=np.int64)
            i = j = 0; idx = []
            for k, f in zip(part.slide_id, files):
                n = len(f['features']); m = len(f['images'])
                for c in cols:
                    H[f'cells/{c}'][i:i + n] = f['cells'][c][:]
                H['cells/slide_id'][i:i + n] = np.array([k.encode()] * n, 'S8')
                ii = f['cells/image_index'][:]; H['cells/image_index'][i:i + n] = np.where(ii >= 0, ii + j, -1)
                H['features'][i:i + n] = f['features'][:]
                for a0 in range(0, m, 4096):
                    H['images'][j + a0:j + min(m, a0 + 4096)] = f['images'][a0:a0 + 4096]
                H['images_cell_row'][j:j + m] = i + np.flatnonzero(ii >= 0)[np.argsort(ii[ii >= 0])]
                idx.append(dict(slide_id=k, cell_start=i, cell_stop=i + n, image_start=j, image_stop=j + m)); i += n; j += m
                f.close()
            ix = pd.DataFrame(idx)
            H['slides/slide_id'] = ix.slide_id.str.encode('ascii').to_numpy().astype('S8')
            for c in ['cell_start', 'cell_stop', 'image_start', 'image_stop']:
                H[f'slides/{c}'] = ix[c].to_numpy(np.int64)
        tmp.replace(dst); print(shard, len(part), 'slides', N, 'cells', M, 'images', round(dst.stat().st_size / 1e9, 2), 'GB', flush=True)
    s.drop(columns='donor_id').to_csv(OUT / 'slides.csv', index=False)
    pd.DataFrame(dict(cell_type_id=range(11), cell_type=CLASSES + ['Unclassified'])).to_csv(OUT / 'cell_types.csv', index=False)
    man = [dict(file=f.name, bytes=f.stat().st_size, sha256=sha(f)) for f in sorted(OUT.glob('spectra_test_*.h5'))]
    pd.DataFrame(man).to_csv(OUT / 'MANIFEST.csv', index=False)
    missing = [dict(slide_id=k, **m) for k, r in recs.items() for m in r['missing']]
    pd.DataFrame(missing).to_csv(OUT / 'images_not_available.csv', index=False)


def validate():
    import h5py
    s = pd.read_csv(OUT / 'slides.csv', dtype={'slide_id': str, 'tube_id': str}); man = pd.read_csv(OUT / 'MANIFEST.csv')
    banned = {'patient_id', 'friendly_id', 'donor_id', 'study', 'draw_date', 'sites'}; assert not banned & set(s.columns)
    inv = pd.read_csv(INV, dtype=str).set_index('slide_id'); res = dict(slides=0, cells=0, model_input=0, images=0, attributed_cells=0)
    rng = np.random.default_rng(0); corr = []
    for r in man.itertuples():
        p = OUT / r.file; assert sha(p) == r.sha256
        with h5py.File(p, 'r') as H:
            sl = H['slides/slide_id'][:].astype(str); st = H['slides/cell_start'][:]; sp = H['slides/cell_stop'][:]
            mi = H['cells/model_input'][:]; ii = H['cells/image_index'][:]; rel = H['cells/spectra_attribution'][:]
            assert (ii[~mi] == -1).all() and (H['images_cell_row'][:] == np.flatnonzero(ii >= 0)[np.argsort(ii[ii >= 0])]).all()
            assert np.isnan(rel[~mi]).all()
            for k, a, b in zip(sl, st, sp):   # spot-check embeddings against the frozen local cache
                if rng.random() < .1:
                    np.testing.assert_array_equal(H['features'][a:b], np.load(inv.loc[k, 'raw_cache']))
            # crop centre (3x3 mean) tracks the source channel means across imaged cells
            rows = H['images_cell_row'][:]; pick = np.sort(rng.choice(len(rows), min(2000, len(rows)), replace=False))
            im = H['images'][pick]; cen = im[:, 36:39, 36:39].mean((1, 2))
            for c, col in enumerate(['DAPI_mean', 'TRITC_mean', 'CY5_mean', 'FITC_mean']):
                corr.append(np.corrcoef(cen[:, c], H[f'cells/{col}'][:][rows[pick]])[0, 1])
            res['slides'] += len(sl); res['cells'] += len(mi); res['model_input'] += int(mi.sum()); res['images'] += int((ii >= 0).sum())
            res['attributed_cells'] += int(np.isfinite(rel).sum())
    assert res['slides'] == len(s) == len(set(s.slide_id))
    res.update(crop_centre_vs_channel_mean_corr_min=float(np.min(corr)), crop_centre_vs_channel_mean_corr_median=float(np.median(corr)),
               total_bytes=int(man.bytes.sum()), shards=len(man), banned_columns_present=False,
               population_slides=s.population.value_counts().to_dict())
    (OUT / 'validation.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'slides':
        run_slides(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    elif cmd == 'pack':
        pack()
    else:
        validate()
