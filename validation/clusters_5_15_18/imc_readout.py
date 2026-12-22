"""IMC signal QC and marker readout for cells linked by imc_register.py on the five newly registered slides. Run with the OpenIMC venv python (~/Documents/OpenIMC/.venv/bin/python). Read-only on the IMC drive.

Method is unchanged from validation/imc/segment_openimc.py (imported, not copied):
OpenIMC Cellpose nuclei d7 + d14 merged, expanded 3 px; features_v4 (outlier-only hot-pixel removal n_sd 5, cell mean
counts, arcsinh cofactor 1, off-cell background); call_positive (Poisson p<0.001, >=3x background, >=0.3 counts/px).

Signal QC (per ROI holding a linked cell): p99.9 of hot-pixel-removed counts per marker channel, from the MCD.
 on earlier slides: usable slides (0A9AC01, 055048, 0A63004, 0ADD705) have CD45 p99.9 17-46 counts,
slides judged dead (0A90903, 0B8D301, 0BB7401) 1-3; most other markers are sparse even on usable slides (CD31/EpCAM p99.9
1-4), so a per-marker threshold is not a usability test. A ROI is usable if CD45 p99.9 >= 10 counts; marker calls
(call_positive, unchanged) are reported only for cells in usable ROIs."""
from pathlib import Path
import sys, re, subprocess
import numpy as np, pandas as pd, tifffile
from skimage.segmentation import expand_labels
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'validation/imc'))
import segment_openimc as so  # noqa: E402
AN = REPO / 'analyses/molecular_clusters_5_15_18_20261222'
OUT = REPO / 'runs/molecular_clusters_5_15_18_20261222/openimc'; OUT.mkdir(parents=True, exist_ok=True)
USABLE = 10.0
SKIP = ('dna1', 'dna2', 'histoneh3', 'icsk1', 'icsk2')


def signal_qc(mcd, acq):
    from readimc import MCDFile
    from openimc.processing.denoising import _apply_hot_pixel_step
    i, j = map(int, re.fullmatch(r'slide_(\d+)_acq_(\d+)', acq).groups())
    with MCDFile(mcd) as fh:
        a = fh.slides[i].acquisitions[j]; img = fh.read_acquisition(a)
        names = [f'{l}_{n}' for l, n in zip(a.channel_labels, a.channel_names)]
    q = {}
    for k, n in enumerate(names):
        x = _apply_hot_pixel_step(img[k].astype(np.float32), {'method': 'n_sd_local_median', 'n_sd': 5.0})
        q[n] = float(np.percentile(x, 99.9))
    return q


GOOD = ['055048', '0750910', '075469', '09E3D02', '0A63004', '0A73E07', '0A73E08', '0A78F08', '0B86902', '078708', '0ADD705', '0ADD708', '059588', '0A9AC01']


def earlier():
    """Filter-passing cluster 5/15/18 cells from the earlier IMC linkage (imc_existing.py) on usable-signal slides."""
    E = pd.read_csv(AN / 'imc_linked_cells_v2_private.csv', dtype={'slide_id': str}, low_memory=False)
    return E[E.cluster.isin([5, 15, 18]) & (E.pass_filters == True) & E.slide_id.isin(GOOD) & E.roi.str.endswith('.txt')]


def main(tag='newslides'):
    L = pd.read_parquet(AN / 'imc_reg_linked_clustered_private.parquet') if tag == 'newslides' else earlier()
    qc_rows, rows = [], []
    for roi, g in L.groupby('roi'):
        sid = g.slide_id.iloc[0]; acq_n = int(re.search(r'_(\d+)\.txt$', roi).group(1)); frame_cell = '_'.join(roi.split('_')[1:3])
        mcd = so.IMC / sid / f'{sid}.mcd'; d = OUT / roi.rsplit('.', 1)[0]; d.mkdir(exist_ok=True)
        acq, chans = so.find_acquisition(mcd, frame_cell, acq_n)
        if acq is None:
            print(roi, 'no unique MCD acquisition', flush=True); continue
        q = signal_qc(mcd, acq)
        mk = {n: v for n, v in q.items() if so.norm(n) not in SKIP}
        dna = [c for c in chans if so.norm(c) in ('dna1', 'dna2')]
        cd45 = max([v for n, v in mk.items() if so.norm(n) == 'cd45'] or [np.nan])
        qc_rows.append(dict(slide_id=sid, roi=roi, DNA_p999=max(q[c] for c in dna), n_markers=len(mk), n_ge10=sum(v >= USABLE for v in mk.values()),
                            CD45_p999=cd45, roi_usable=bool(cd45 >= USABLE), **{f'{so.norm(n)}_p999': v for n, v in mk.items()}))
        feat = d / 'features.csv'
        try:
            if not feat.exists():
                masks = {}
                for diam in (7, 14):
                    sd = d / f'nuclei_d{diam}'
                    if not list(sd.glob('*_segmentation_masks.tif')):
                        subprocess.run([str(so.OI), 'segment', str(mcd), str(sd), '--acquisition', acq, '--method', 'cellpose', '--model', 'nuclei', '--nuclear-channels', ','.join(dna),
                                        '--diameter', str(diam), '--cellprob-threshold', '-3', '--arcsinh', *so.DENOISE, '--gpu-id', '0'], check=True, capture_output=True)
                    masks[diam] = tifffile.imread(next(sd.glob('*_segmentation_masks.tif')))
                nuc = so.merge(masks[7], masks[14]); tifffile.imwrite(d / 'nuclei_merged.tif', nuc.astype(np.int32))
                cell = expand_labels(nuc, 3); tifffile.imwrite(d / 'cells_expanded3.tif', cell.astype(np.int32))
                subprocess.run([str(so.OI), 'extract-features', str(mcd), str(feat), '--mask', str(d / 'cells_expanded3.tif'), '--acquisition', acq, '--morphological', '--intensity', *so.DENOISE],
                               check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(roi, 'OpenIMC failed:', (e.stderr or b'')[-300:], flush=True); continue
        f = pd.read_csv(feat); mask = tifffile.imread(d / 'cells_expanded3.tif'); nucm = tifffile.imread(d / 'nuclei_merged.tif')
        well = str(f.source_well.iloc[0])
        fv, bg = so.features_v4(mcd, acq, chans, mask)
        f = f[['cell_id', 'area_um2', 'centroid_x', 'centroid_y']].merge(fv, on='cell_id', validate='1:1')
        for _, c in g.iterrows():
            r0, c0 = int(round(c.imc_row)), int(round(c.imc_col))
            inb = 0 <= r0 < mask.shape[0] and 0 <= c0 < mask.shape[1]
            lab = int(mask[r0, c0]) if inb else 0
            how = 'inside nucleus' if inb and nucm[r0, c0] > 0 and lab else ('inside expanded cell' if lab else '')
            if lab == 0:
                dd = np.hypot(f.centroid_x - c.imc_col, f.centroid_y - c.imc_row); jj = dd.idxmin()
                lab, how = (int(f.cell_id[jj]), 'nearest<=4um') if dd[jj] <= 4 else (0, 'not segmented')
            row = dict(slide_id=sid, roi=roi, acquisition_verified=well == frame_cell, source_row=int(c.source_row), cluster=int(c.cluster),
                       pass_filters=bool(c.pass_filters), match=how, roi_cells=len(f), IF_CK=c.TRITC_mean, IF_CD45_CD31=c.CY5_mean, IF_VIM=c.FITC_mean,
                       IF_DAPI=c.DAPI_mean, IF_area=c.area, roi_usable=qc_rows[-1]['roi_usable'], CD45_p999=qc_rows[-1]['CD45_p999'])
            if lab:
                cell = f[f.cell_id == lab].iloc[0]; row.update(area_um2=cell.area_um2)
                for k, alts in so.KEY + [('CD56', ['cd56']), ('HLADR', ['hladr']), ('CD20', ['cd20']), ('CD4', ['cd4']), ('CD8', ['cd8a', 'cd8'])]:
                    col = next((f'{ch}_asinh' for ch in chans if so.norm(ch) in alts and f'{ch}_asinh' in f.columns), None)
                    if col:
                        v = float(cell[col]); b = bg[col[:-6]]; ch = col[:-6]
                        row.update({f'{k}_asinh': v, f'{k}_bg': b, f'{k}_pct': float((f[col] < v).mean() * 100), f'{k}_p999': q[ch],
                                    f'{k}_pos': so.call_positive(np.sinh(v), np.sinh(b), cell.area_um2) if qc_rows[-1]['roi_usable'] else None})
            rows.append(row)
        print(roi, 'well', well, 'cells', len(f), 'CD45 p99.9', round(qc_rows[-1]['CD45_p999'], 1), flush=True)
    pd.DataFrame(qc_rows).to_csv(AN / f'imc_signal_qc_{tag}_private.csv', index=False)
    P = pd.DataFrame(rows)
    order = {'inside nucleus': 0, 'inside expanded cell': 1, 'nearest<=4um': 2, 'not segmented': 3}
    P = P.assign(_o=P.match.map(order)).sort_values(['_o', 'roi']).drop_duplicates(['slide_id', 'source_row']).drop(columns='_o')
    P.to_csv(AN / f'imc_profiles_{tag}_private.csv', index=False)
    print(P.match.value_counts())


if __name__ == '__main__':
    main(*sys.argv[1:])
