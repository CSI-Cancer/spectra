"""IMC, step B: register additional IMC slides of study patients (any slide of the patient) and
link every top-10k candidate cell inside each registered ROI, so cells of clusters 5, 15 and 18 can be profiled.

Same registration and QC as validation/imc/link.py (coarse DNA-to-DAPI search, nucleus affine
refinement, constrained-rotation fallback; ROI passes if >=40% of IMC nuclei match within the residual rule), same
marker readout (mean counts in a 4-px disk at the nearest IMC DNA peak within 4 px). Differences: candidate cells come
from the Blue top-10k parquet (local source copies were removed), and only ROIs on frames holding at least one
filter-passing cell of clusters 5, 15 or 18 are registered (feasibility.py frame table). Saved registrations in this
folder are reused. Read-only on the raw image store, the BLUE v2 embedding store and the IMC drive.
Usage: python imc_register.py SLIDE [SLIDE ...]
Outputs: analyses/molecular_clusters_5_15_18_20261222/imc_reg/{slide}_registration.csv, {slide}_linked_private.parquet"""
from pathlib import Path
import sys, re, os, json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / 'validation/imc'))
from register import imc_roi, if_frame, register, refine, nuclei, IMC  # noqa: E402
from expanded import blue_index  # noqa: E402
from feasibility import OUT  # noqa: E402
REG = OUT / 'imc_reg'; REG.mkdir(exist_ok=True)
TARGET = [5, 15, 18]


def target_frames(sid):
    i = pd.read_csv(OUT / 'imc_roi_frame_cells_private.csv', dtype={'slide_id': str})
    i = i[(i.slide_id == sid) & i.cluster.isin(TARGET) & i.pass_wbc & i.pass_bright & (i.pass_qc != False)]
    return set(i.frame_id.astype(int))


def run(sid, top):
    frames = target_frames(sid)
    todo = []
    for f in sorted(os.listdir(IMC / sid)):
        m = re.fullmatch(rf'{sid}_(\d+)_(-?\d+)_(\d+)\.txt', f)
        if m and int(m.group(1)) in frames:
            todo.append(dict(slide_id=sid, file=f, frame=int(m.group(1)), acq=int(m.group(3))))
    pf = REG / f'{sid}_registration.csv'
    prev = pd.read_csv(pf).set_index('file') if pf.exists() else None
    src_all = pq.read_table(top[sid], columns=['frame_id', 'x', 'y', 'area', 'DAPI_mean', 'TRITC_mean', 'CY5_mean', 'FITC_mean']).to_pandas().reset_index(names='source_row')
    regs, linked = [], []
    print(sid, 'frames', len(frames), 'ROIs', len(todo), flush=True)
    for k, r in enumerate(todo, 1):
        t0 = time.time()
        try:
            arr, cols = imc_roi(IMC / sid / r['file'])
            dna = arr[[i for i, c in enumerate(cols) if 'DNA' in c]].sum(0)
            dapi = if_frame(sid, r['frame'])
            if prev is not None and r['file'] in prev.index and isinstance(prev.loc[r['file']].get('affine'), str):
                rr = {**prev.loc[r['file']].to_dict(), **r}; A = np.array(json.loads(rr['affine']))
            else:
                reg = register(dna, dapi, px_grid=(0.57, 0.59, 0.61)); A, diag = refine(reg, dna, dapi); constrained = False
                if not (diag['matched_frac'] >= .4 and diag['median_residual_if_px'] < 4):
                    reg2 = register(dna, dapi, px_grid=(0.57, 0.58, 0.59), angles=range(86, 93, 2)); A2, d2 = refine(reg2, dna, dapi)
                    if d2['median_residual_if_px'] < diag['median_residual_if_px']:
                        reg, A, diag, constrained = reg2, A2, d2, True
                rr = dict(r, constrained_rotation=constrained, coarse_score=reg['score'], angle=reg['angle'], mirror=reg['mirror'], **diag,
                          affine=json.dumps(A.tolist()), qc_pass=bool(diag['matched_frac'] >= .4 and diag['median_residual_if_px'] < 4), seconds=round(time.time() - t0, 1))
            regs.append(rr)
            if not bool(rr['qc_pass']):
                print(k, r['file'], 'QC fail', flush=True); continue
            src = src_all[src_all.frame_id == r['frame']]
            P = (np.linalg.inv(A) @ np.c_[src.x, src.y, np.ones(len(src))].T).T
            src = src.assign(imc_col=P[:, 0], imc_row=P[:, 1])
            src = src[(src.imc_col > 8) & (src.imc_col < arr.shape[2] - 8) & (src.imc_row > 8) & (src.imc_row < arr.shape[1] - 8)]
            if len(src):
                pk = nuclei(dna, 1.0, 3, 80); d, j = cKDTree(pk).query(src[['imc_col', 'imc_row']].to_numpy())
                cc = np.where(d < 4, pk[j, 0], src.imc_col); r0s = np.where(d < 4, pk[j, 1], src.imc_row)
                yy, xx = np.mgrid[:arr.shape[1], :arr.shape[2]]
                vals = [arr[:, (xx - c0) ** 2 + (yy - r0) ** 2 <= 16].mean(1) for c0, r0 in zip(cc, r0s)]
                names = [re.sub(r'\(.*\)', '', c) for c in cols]
                names = [n if names[:i].count(n) == 0 else f'{n}_{names[:i].count(n) + 1}' for i, n in enumerate(names)]
                linked.append(pd.concat([src.assign(slide_id=sid, roi=r['file'], nucleus_snap_px=d), pd.DataFrame(np.array(vals), columns=names, index=src.index)], axis=1))
            print(k, r['file'], 'ok', round(rr['matched_frac'], 2), 'cells', len(src), flush=True)
        except Exception as e:
            regs.append(dict(r, error=repr(e))); print(k, r['file'], 'ERROR', repr(e), flush=True)
        pd.DataFrame(regs).to_csv(pf, index=False)
    if linked:
        pd.concat(linked, ignore_index=True).to_parquet(REG / f'{sid}_linked_private.parquet', index=False)


if __name__ == '__main__':
    top, _ = blue_index()
    for s in sys.argv[1:]:
        run(s, top)
