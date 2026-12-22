"""Figure 5 - what the main high-attention clusters are: per-cell imaging mass cytometry (a) and
single-cell low-pass WGS copy-number profiles (b). Data: validation/single_cell_cnv/figure_data.py per_cell
(no patient identifiers)."""
import json
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import sx
from sx import INK, MUTED, RULE, SPECTRA, FAINT, CONTROL

D = sx.REPO / 'analyses/cnv_attribution_20261112/figure_data'
DX = sx.REPO / 'analyses/molecular_clusters_5_15_18_20261222/figure5_ext'
MARKERS = ['EpCAM', 'CD44', 'CD31', 'CD14', 'CD68', 'CD66b', 'CD3', 'CD45RA', 'CD61']
ORDER = [20, 21, 17, 10, 16]
NEW = [5, 15, 18]   # under the expanded (same-tube, model-input-eligible) rule
CMAP = LinearSegmentedColormap.from_list('cn', ['#2C6FAD', '#FFFFFF', '#C0392B'])


def names():
    L = sx.REPO / 'analyses/figure3_locked6_attribution_20261111/leiden'
    num = pd.read_csv(L / 'cluster_display_numbers.csv').set_index('cluster').number
    return {int(num[k]): v for k, v in pd.read_csv(L / 'cluster_names.csv', index_col=0).name.items()}


def emphasis():
    L = sx.REPO / 'analyses/figure3_locked6_attribution_20261111/leiden'
    num = pd.read_csv(L / 'cluster_display_numbers.csv').set_index('cluster').number
    t = pd.read_csv(L / 'cluster_table.csv', index_col=0)
    return {int(num[k]): float(v) for k, v in t.emphasis_log2_cancer.items()}


def build(equal_rows=False):
    sx.style(); nm = names(); emph = emphasis()
    I = pd.read_csv(D / 'imc_cells.csv'); z = np.load(D / 'cnv_matrix.npz')
    ce = pd.read_csv(DX / 'imc_cells_existing_cancer.csv'); assert (ce.cluster.to_numpy() == I.cluster.to_numpy()).all(); I['cancer'] = ce.cancer; I['patient'] = ce.patient_index
    # example images of all clusters, centred on the cell by 10x-patch matching (fig5_thumbs_centred.py; same cells as before)
    TH = json.loads((DX / 'thumbs_all.json').read_text()); tz = dict(np.load(DX / 'thumbs_all.npz'))
    # clusters 5, 15, 18: expanded inclusion rule, see validation/clusters_5_15_18/fig5_data_ext.py
    IX = pd.read_csv(DX / 'imc_cells_ext.csv').rename(columns={'patient_index': 'patient'}); zx = np.load(DX / 'cnv_matrix_ext.npz')
    import matplotlib as _mpl   # one distinct colour per patient (no reuse): tab20 + tab20b + tab20c, 60 colours
    PPAL = [_mpl.colors.to_hex(c_) for c_ in list(_mpl.colormaps['tab20'].colors) + list(_mpl.colormaps['tab20b'].colors) + list(_mpl.colormaps['tab20c'].colors)]
    TS = .34   # every example image (a and b) has this size
    I = pd.concat([I, IX[I.columns.intersection(IX.columns)]], ignore_index=True)

    # ---------- a: IMC, one column per cell ----------
    cl_imc = [c for c in ORDER + NEW if (I.cluster == c).any()]
    XL, XR = .72, 6.95   # common left/right edges of panels a and b
    gap, x0, w_avail = .14, XL, XR - XL
    ncell = np.array([(I.cluster == c).sum() for c in cl_imc], float)
    wmin = np.full(len(cl_imc), .2)   # room for the cluster number (no example images in a)
    lo, hi = 0., 1.
    for _ in range(60):   # cell size such that the columns fill the available width
        sq = (lo + hi) / 2; lo, hi = (sq, hi) if np.maximum(ncell * sq, wmin).sum() + gap * (len(cl_imc) - 1) < w_avail else (lo, sq)
    wcol = np.maximum(ncell * sq, wmin)
    rp = max(sq, .085)   # row pitch: at least one 5.8-pt label line, so marker names do not overlap
    rows = ['Patient', 'Cancer type'] + MARKERS; top = .32
    AH = top + len(rows) * rp + .3
    BH = 3.825   # panel b height kept from the version with example images in a; page height follows
    pg = sx.Page(7.0, AH + .33 + BH + .36)   # <= 170 mm tall (Nature)
    pg.letter(.02, .02, 'a')
    a = pg.ax(0, 0, 7.0, AH, panel='a'); a.set_xlim(0, 7.0); a.set_ylim(AH, 0); a.axis('off')
    for yy, lab in [(.18, 'Cluster')]:
        a.text(x0 - .06, yy, lab, fontsize=5.8, ha='right', va='center')
    for j, r in enumerate(rows):
        a.text(x0 - .06, top + (j + .5) * rp, r, fontsize=5.8, ha='right', va='center')
    x = x0
    for c, wc in zip(cl_imc, wcol):
        g = I[I.cluster == c].copy()
        g['_k'] = g[MARKERS].fillna(0).dot(2 ** np.arange(len(MARKERS))[::-1]); g = g.sort_values(['control', 'patient', '_k'], ascending=[True, True, False])   # cells of a patient side by side
        a.text(x, .18, f'{c}', fontsize=6.5, fontweight='bold', va='center')
        for i, r in enumerate(g.itertuples()):
            cx = x + i * sq
            a.add_patch(Rectangle((cx + .008, top + .008), sq - .016, rp - .016, color=PPAL[int(r.patient) % len(PPAL)], lw=0))
            a.add_patch(Rectangle((cx + .008, top + rp + .008), sq - .016, rp - .016, color=CONTROL if r.control else sx.CANCER_COL.get(r.cancer, '#9A9A9A'), lw=0))
            for j, m in enumerate(MARKERS, start=2):
                v = getattr(r, m)
                if pd.isna(v):
                    continue
                a.add_patch(Rectangle((cx + .008, top + j * rp + .008), sq - .016, rp - .016, color=INK if v == 1 else FAINT, lw=0))
        x += wc + gap
    yl = top + len(rows) * rp + .1
    a.add_patch(Rectangle((x0, yl), .1, .1, color=INK, lw=0)); a.text(x0 + .14, yl + .05, 'Positive', fontsize=5.6, va='center')
    a.add_patch(Rectangle((x0 + .8, yl), .1, .1, color=FAINT, lw=0)); a.text(x0 + .94, yl + .05, 'Negative', fontsize=5.6, va='center')
    a.add_patch(Rectangle((x0 + 1.5, yl), .1, .1, facecolor='white', edgecolor=MUTED, lw=.4)); a.text(x0 + 1.64, yl + .05, 'Not in panel', fontsize=5.6, va='center')   # unmeasured markers are left blank
    # cancer-type legend shared by a (first row) and b (Cancer strip)
    xl = x0 + 2.45; a.text(xl, yl + .05, 'Cancer type', fontsize=5.6, va='center'); xl += .6
    for ct_, w_ in [('Prostate', .58), ('Breast', .52), ('Lung', .44), ('Bladder', .55), ('Non-cancer control', 1.0)]:
        a.add_patch(Rectangle((xl, yl), .1, .1, color=CONTROL if ct_ == 'Non-cancer control' else sx.CANCER_COL[ct_], lw=0)); a.text(xl + .14, yl + .05, ct_, fontsize=5.6, va='center'); xl += w_

    # ---------- b: copy-number heatmap, one row per sequenced cell ----------
    pg.letter(.02, AH + .07, 'b')
    M, ch, cl, pid, alt = z['M'], z['chrom'], z['cluster'], z['patient'], z['altered']
    M = np.vstack([M, zx['M']]); cl = np.concatenate([cl, zx['cluster']]); pid = np.concatenate([pid, zx['patient'] + pid.max() + 1])
    alt = np.concatenate([alt, zx['altered']]); assert (zx['chrom'] == ch).all()
    ALL = ORDER + NEW
    gapb, btop = .075, AH + .33; bh = BH
    hmin = np.full(len(ALL), TS + .04)
    counts = np.array([(cl == c).sum() for c in ALL], float); avail = bh - gapb * (len(ALL) - 1)
    rh = avail / counts.sum()
    for _ in range(50):   # proportional heights with a minimum, so each cluster has room for its labels/example images
        small = counts * rh < hmin; rh *= (avail - hmin[small].sum()) / max((counts * rh)[~small].sum(), 1e-9)
    hs = np.maximum(hmin, counts * rh); assert hs.sum() <= avail + 1e-6, (hs.sum(), avail)
    hd = hs.copy()   # heatmap height per cluster
    if equal_rows:   # variant: the same height per sequenced cell in every cluster; blocks keep room for their example images
        lo, hi = 0., 1.
        for _ in range(60):
            r_ = (lo + hi) / 2; lo, hi = (r_, hi) if np.maximum(hmin, counts * r_).sum() < avail else (lo, r_)
        hd = counts * lo; hs = np.maximum(hmin, hd)
    ts = TS; tx0 = XR - (3 * ts + 2 * .02)   # example images end at the right edge
    pg.text(tx0, btop - .26, 'Molecularly profiled\nexample cells', fontsize=5.5, linespacing=1.05)
    y = btop; hx = XL; hw = tx0 - .18 - .33 - .05 - hx   # heatmap from the left edge to the strips
    pg.text(.05, btop + .02, 'Cluster', fontsize=5.8)   # header of the cluster labels, clear of the panel letter
    canc = np.concatenate([z['cancer'], zx['cancer']])
    assert pid.max() < len(PPAL), 'more patients than distinct colours'
    from matplotlib.colors import ListedColormap, to_rgb
    sx0 = hx + hw + .05; sw = .09
    def strip(x, rows_rgb, top_, hh):
        sa = pg.ax(x, top_, sw, hh); sa.imshow(np.array(rows_rgb)[:, None, :], aspect='auto', interpolation='nearest'); sa.set_xticks([]); sa.set_yticks([])
        for s_ in sa.spines.values():
            s_.set_visible(False)
    for c, h, hh in zip(ALL, hs, hd):
        k = np.flatnonzero(cl == c)
        if not len(k):
            continue

        for j, t in enumerate([t for t in TH if t['cluster'] == c and t['kind'] == 'WGS'][:3]):
            ta = pg.ax(tx0 + j * (ts + .02), y + .02, ts, ts); ta.imshow(tz[t['key']], interpolation='lanczos'); ta.set_xticks([]); ta.set_yticks([])
            sx.scalebar(ta, tz[t['key']].shape[0], t['field_um'] / tz[t['key']].shape[0], um=10, lw=.7)
            for s_ in ta.spines.values():
                s_.set_visible(True); s_.set_linewidth(.8); s_.set_color(INK if t['kind'] == 'WGS' else SPECTRA)
            lab = t['label'] + (' (10x)' if t['mag'] == '10x' else '')
            pg.text(tx0 + j * (ts + .02) + ts / 2, y + ts + .04, lab, fontsize=5, ha='center', linespacing=1.05)
        ax = pg.ax(hx, y, hw, hh, panel=f'b{c}')
        ax.imshow(M[k], aspect='auto', cmap=CMAP, vmin=-1, vmax=1, interpolation='nearest')
        for b_ in np.flatnonzero(np.diff(pid[k]) != 0):
            ax.axhline(b_ + .5, color=INK, lw=.5)
        for cb in np.flatnonzero(np.diff(ch) != 0):
            ax.axvline(cb + .5, color=RULE, lw=.3)
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(True); s_.set_linewidth(.4); s_.set_color(MUTED)
        strip(sx0, [to_rgb(PPAL[p_ % len(PPAL)]) for p_ in pid[k]], y, hh)
        strip(sx0 + .12, [to_rgb(CONTROL if c_ == 'Control' else sx.CANCER_COL.get(c_, '#9A9A9A')) for c_ in canc[k]], y, hh)
        strip(sx0 + .24, [to_rgb(INK if a_ else FAINT) for a_ in alt[k]], y, hh)
        ym = y + max(hh, .3) / 2   # label centre: on the heatmap (or the top of the block for short heatmaps)
        pg.text(.05, ym - .1, f'{c}', fontsize=6.5, fontweight='bold')   # cluster number and number of patients only
        pg.text(.05, ym + .02, f'{len(np.unique(pid[k]))} patients', fontsize=5.6)
        y += h + gapb
    last = ax
    mids = [np.flatnonzero(ch == c).mean() for c in range(1, 23)]
    last.set_xticks(mids); last.set_xticklabels([str(c) if c in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22) else '' for c in range(1, 23)], fontsize=5.6)
    last.tick_params(axis='x', length=0, pad=2); last.set_xlabel('Chromosome (autosomes)', fontsize=6)
    for i_, lab_ in enumerate(['Patient', 'Cancer', 'Altered']):
        pg.text(sx0 + .045 + i_ * .12, btop - .04, lab_, fontsize=5.5, rotation=90, ha='center', va='bottom')
    lx = hx + 2.85   # next to the copy-number colour bar (cancer type legend in a)
    for i_, (lab_, col_) in enumerate([('Copy-number altered', INK), ('Not altered', FAINT)]):
        xx, yy = lx, btop - .3 + i_ * .13
        pg.fig.patches.append(Rectangle((xx / pg.w, 1 - (yy + .09) / pg.h), .08 / pg.w, .08 / pg.h, transform=pg.fig.transFigure, color=col_, lw=0))
        pg.text(xx + .11, yy, lab_, fontsize=5.5)
    cb = pg.ax(hx, btop - .2, .9, .07); cb.imshow(np.linspace(-1, 1, 100)[None], aspect='auto', cmap=CMAP); cb.set_yticks([])
    cb.set_xticks([0, 49.5, 99]); cb.set_xticklabels(['−1', '0', '+1'], fontsize=5.6); cb.tick_params(length=1.5, pad=1)
    pg.text(hx + .98, btop - .23, 'Copy number, log2 ratio to cell median', fontsize=5.6)
    sx.export(pg, 'figure5', 'Figure5_equal_rows' if equal_rows else 'Figure5', column_groups=[[f'b{c}' for c in ALL if (cl == c).any()]],
              exemptions=[dict(panels=[f'b{c}' for c in ALL if (cl == c).any()], checks=['vertical-gutter'], reason='equal-rows variant: blank space under short heatmaps')] if equal_rows else [])
    I.to_csv(sx.ROOT / 'figure5/imc_cells_source.csv', index=False)
    pd.DataFrame(dict(cluster=cl, patient_index=pid, cancer_type=canc, altered=alt)).to_csv(sx.ROOT / 'figure5/sequenced_cells_source.csv', index=False)


if __name__ == '__main__':
    import sys
    build(equal_rows='equal_rows' in sys.argv[1:])   # 'equal_rows': variant with the same height per sequenced cell (Figure5_equal_rows)
