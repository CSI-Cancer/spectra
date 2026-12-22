"""Primary-tube-only Zenodo release.

Copies the primary-group slides (slides.csv primary_group == True; 1,551 of 1,686) out of the validated full test release
shards into new shards of 100 slides, byte-for-byte per dataset slice (same dtypes, compression and attributes), and
rewrites slides.csv (new shard names), MANIFEST.csv and cell_types.csv. The source release is read only.
Then run:  SPECTRA_RELEASE_DIR=<new> python export.py validate
Usage: subset_primary.py SRC_DIR DST_DIR"""
from pathlib import Path
import sys, hashlib, shutil
import numpy as np, pandas as pd, h5py

SLIDES_PER_SHARD = 100


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(src, dst):
    src, dst = Path(src), Path(dst); dst.mkdir(parents=True, exist_ok=False)
    man = pd.read_csv(src / 'MANIFEST.csv')
    for r in man.itertuples():   # source must be the validated release
        assert sha(src / r.file) == r.sha256, r.file
    s = pd.read_csv(src / 'slides.csv', dtype={'slide_id': str, 'tube_id': str})
    p = s[s.primary_group].reset_index(drop=True).copy()
    p['shard_src'] = p.shard
    p['shard'] = [f'spectra_test_{i // SLIDES_PER_SHARD:02d}.h5' for i in range(len(p))]
    # per source shard: slide -> row ranges
    rng = {}
    for f in sorted(set(p.shard_src)):
        with h5py.File(src / f, 'r') as H:
            for k, a, b, c, d in zip(H['slides/slide_id'][:].astype(str), H['slides/cell_start'][:], H['slides/cell_stop'][:],
                                     H['slides/image_start'][:], H['slides/image_stop'][:]):
                rng[k] = (f, int(a), int(b), int(c), int(d))
    for shard, part in p.groupby('shard', sort=True):
        tmp = (dst / shard).with_suffix('.partial')
        R = [rng[k] for k in part.slide_id]
        N = sum(b - a for _, a, b, _, _ in R); M = sum(d - c for _, _, _, c, d in R)
        with h5py.File(src / R[0][0], 'r') as T, h5py.File(tmp, 'w') as H:
            H.attrs.update(dict(T.attrs))
            for name in list(T['cells'].keys()):
                ds = T[f'cells/{name}']
                H.create_dataset(f'cells/{name}', shape=(N,), dtype=ds.dtype, compression='gzip', compression_opts=4 if ds.dtype.kind != 'S' else None,
                                 shuffle=ds.dtype.kind != 'S', chunks=(min(N, 65536),))
            H.create_dataset('features', shape=(N, 512), dtype=T['features'].dtype, compression='gzip', compression_opts=4, shuffle=True, chunks=(1024, 512))
            H.create_dataset('images', shape=(M,) + T['images'].shape[1:], dtype=T['images'].dtype, compression='gzip', compression_opts=4, shuffle=True,
                             chunks=(64,) + T['images'].shape[1:])
            H.create_dataset('images_cell_row', shape=(M,), dtype=np.int64)
            cols = list(T['cells'].keys())
        open_ = {}
        with h5py.File(tmp, 'a') as H:
            i = j = 0; idx = []
            for k, (f, a, b, c, d) in zip(part.slide_id, R):
                S = open_.setdefault(f, h5py.File(src / f, 'r'))
                n, m = b - a, d - c
                for col in cols:
                    v = S[f'cells/{col}'][a:b]
                    if col == 'image_index':
                        v = np.where(v >= 0, v - c + j, -1)
                    H[f'cells/{col}'][i:i + n] = v
                H['features'][i:i + n] = S['features'][a:b]
                for o in range(0, m, 4096):
                    H['images'][j + o:j + min(m, o + 4096)] = S['images'][c + o:c + min(m, o + 4096)]
                H['images_cell_row'][j:j + m] = S['images_cell_row'][c:d] - a + i
                idx.append(dict(slide_id=k, cell_start=i, cell_stop=i + n, image_start=j, image_stop=j + m)); i += n; j += m
            ix = pd.DataFrame(idx)
            H['slides/slide_id'] = ix.slide_id.str.encode('ascii').to_numpy().astype('S8')
            for col in ['cell_start', 'cell_stop', 'image_start', 'image_stop']:
                H[f'slides/{col}'] = ix[col].to_numpy(np.int64)
        for S in open_.values():
            S.close()
        tmp.replace(dst / shard); print(shard, len(part), 'slides', N, 'cells', M, 'images', round((dst / shard).stat().st_size / 1e9, 2), 'GB', flush=True)
    p.drop(columns='shard_src').to_csv(dst / 'slides.csv', index=False)
    shutil.copy2(src / 'cell_types.csv', dst / 'cell_types.csv')
    pd.DataFrame([dict(file=f.name, bytes=f.stat().st_size, sha256=sha(f)) for f in sorted(dst.glob('spectra_test_*.h5'))]).to_csv(dst / 'MANIFEST.csv', index=False)
    print(len(p), 'slides;', p.population.value_counts().to_dict())


if __name__ == '__main__':
    main(*sys.argv[1:3])
