"""Supplementary Fig. 4 - attribution sanity checks: cascading model randomization and seed stability."""
import json
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import sx
from sx import INK, MUTED, RULE, SPECTRA, CONTROL

A = sx.REPO / 'analyses/attribution_sanity_20261111'


def build():
    sx.style()
    pg = sx.Page(7.0, 6.69)
    s = pd.read_csv(A / 'summary_median.csv', index_col=0)
    ref = pd.read_csv(A / 'between_seed_reference_median.csv', index_col=0).loc['seed vs seed']

    # a: cascading randomization
    pg.letter(.02, .04, 'a')
    a = pg.ax(.55, .22, 3.15, 1.55, panel='a')
    x = np.arange(len(s))
    for col, lab, c1, mk in [('spearman_signed', 'Rank correlation, signed', SPECTRA, 'o'), ('spearman_abs', 'Rank correlation, magnitude', '#2C7FB8', 's'),
                             ('top50_overlap', 'Top-50 cell overlap', INK, 'D')]:
        a.plot(x, s[col], color=c1, lw=1.2, marker=mk, ms=3.2, label=lab)
    a.axhline(ref.top50_overlap, color=INK, lw=.7, ls=(0, (3, 2)))
    a.text(.9, ref.top50_overlap - .03, 'Top-50 overlap between\nindependently trained seeds', ha='left', va='top', fontsize=5.2, linespacing=1.15)
    a.axhline(0, color=RULE, lw=.6)
    a.set_xticks(x); a.set_xticklabels(['Trained', 'Classifier', '+Norm', '+B6', '+B5', '+B4', '+B3', '+B2', '+B1', '+Input'], rotation=45, ha='right', fontsize=5.6)
    a.set_ylim(-.2, 1.05); a.set_yticks([0, .5, 1]); a.set_ylabel('Agreement with\ntrained-model map', linespacing=1.2)
    a.set_xlabel('Layers re-initialized (cumulative, from the top)')
    a.legend(loc='upper right', fontsize=5.4, handlelength=1.4, borderaxespad=.2, labelspacing=.3)

    # b: Figure 3b emphasis per seed vs ensemble
    pg.letter(4.15, .04, 'b')
    b = pg.ax(4.85, .22, 1.55, 1.55, panel='b')
    e = pd.read_csv(A / 'figure3_emphasis_by_seed.csv', index_col=0)
    for sd, c1, mk in [('17', SPECTRA, 'o'), ('29', CONTROL, 's'), ('43', '#6A4C93', 'D')]:
        b.scatter(e.ensemble, e[sd], s=9, color=c1, marker=mk, lw=0, alpha=.85, label=f'Seed {sd}')
    lim = (-2.2, 1.4)
    b.plot(lim, lim, color=RULE, lw=.6, ls=(0, (2, 2))); b.axhline(0, color=RULE, lw=.5); b.axvline(0, color=RULE, lw=.5)
    b.set_xlim(lim); b.set_ylim(lim); b.set_aspect('equal')
    b.set_xlabel('Emphasis, three-seed ensemble\n(log2, as Fig. 3b)', linespacing=1.2); b.set_ylabel('Emphasis, single seed (log2)')
    b.legend(loc='upper left', fontsize=5.4, handletextpad=.2, borderaxespad=.2, labelspacing=.3)
    # c: how concentrated the evidence is (median and IQR over patients)
    pg.letter(.02, 2.50, 'c')
    c = pg.ax(.55, 2.68, 2.05, 1.40, panel='c')   # narrowed for panel f
    cells = pd.read_parquet(sx.ATTR / 'all_cells.parquet', columns=['donor_id', 'label', 'relevance'])
    xs = np.unique(np.round(np.logspace(0, 3.3, 60)).astype(int)); cur = {0: [], 1: []}; need = []
    for _, g in cells.groupby('donor_id'):
        pos = np.sort(g.relevance.clip(lower=0).to_numpy())[::-1]; cum = np.cumsum(pos) / pos.sum()
        cur[int(g.label.iloc[0])].append(cum[np.minimum(xs, len(cum)) - 1] * 100)
        need.append(dict(label=int(g.label.iloc[0]), cells=len(g), **{f'cells_{q}': int(np.searchsorted(cum, q / 100) + 1) for q in (50, 75, 90)}))
    need = pd.DataFrame(need); rows = []
    for lab, col, name in [(1, SPECTRA, 'Cancers'), (0, CONTROL, 'Non-cancer controls')]:
        arr = np.array(cur[lab]); q = np.percentile(arr, [25, 50, 75], axis=0)
        c.fill_between(xs, q[0], q[2], color=col, alpha=.18, lw=0); c.plot(xs, q[1], color=col, lw=1.2, label=f'{name} ({len(arr)})')
        rows += [dict(group=name, cells=int(x), q25=a_, median=b_, q75=c_) for x, a_, b_, c_ in zip(xs, *q)]
    for qq in (50, 75, 90):
        n = need[need.label == 1][f'cells_{qq}'].median()
        c.plot([1, n, n], [qq, qq, 0], color=INK, lw=.5, ls=(0, (1, 1.5)))
        c.text(n * 1.12, qq - 3, f'{n:.0f} cells', fontsize=5.6, va='top')
    c.set_xscale('log'); c.set_xlim(1, 2000); c.set_ylim(0, 100); c.set_xticks([1, 10, 100, 1000]); c.set_xticklabels(['1', '10', '100', '1,000'])
    c.set_yticks([0, 50, 75, 90, 100]); c.set_xlabel("Cells, ranked by attribution (median {:,.0f} per patient)".format(need.cells.median()))
    c.set_ylabel('Positive evidence\ncaptured (%)', linespacing=1.2); c.legend(loc='upper left', fontsize=5.6, handlelength=1.4, borderaxespad=.2)
    pd.DataFrame(rows).to_csv(sx.ROOT / 'supplementary/SupplementaryFig4_evidence_concentration_source.csv', index=False)

    population_shapley(pg)
    share_vs_removal(pg)
    sx.export(pg, 'supplementary', 'SupplementaryFig4_attribution_sanity', row_groups=[['a', 'b'], ['c', 'd', 'e']], column_groups=[['a', 'c']],
              exemptions=[dict(panels=['a', 'b', 'c', 'd', 'e', 'f'], checks=['panel-width', 'horizontal-gutter', 'column', 'vertical-gutter'],
                               reason='line plots, square scatters and a full-width heatmap')])
    s.to_csv(sx.ROOT / 'supplementary/SupplementaryFig4_randomization_source.csv'); e.to_csv(sx.ROOT / 'supplementary/SupplementaryFig4_emphasis_by_seed_source.csv')


def population_shapley(pg):
    """d: model emphasis (Fig. 3b) vs each population's share of the cancer-control difference in log-odds (population Shapley,
    cancer types weighted equally); e: share by cancer type. Source: attribution/population_shapley (macro_by_type.py)."""
    S = sx.REPO / 'analyses/population_shapley_20261202'
    macro = pd.read_csv(S / 'gap_by_population_macro8.csv').set_index('cluster')
    pooled = pd.read_csv(S / 'gap_by_population.csv').set_index('cluster')
    per = pd.read_csv(S / 'gap_share_per_cancer_type_ci.csv')
    leiden_of = {v: k for k, v in sx.cluster_numbers().items()}
    from fig3 import PAL   # cluster colors as Fig. 3
    ccol = {n: PAL[leiden_of[n] % len(PAL)] for n in macro.index}
    lum = lambda h: np.dot([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], [.299, .587, .114])
    badge = lambda n: dict(fontsize=5.4, fontweight='bold', ha='center', va='center', color=INK if lum(ccol[n]) > .62 else 'white',
                           bbox=dict(boxstyle='circle,pad=.15', fc=ccol[n], ec='none'))
    sig = macro.lo > 0

    # d: emphasis vs discriminative share
    pg.letter(2.88, 2.50, 'd')
    d = pg.ax(3.50, 2.68, 1.35, 1.40, panel='d')
    em = pooled.fig3b_emphasis_log2_cancer.reindex(macro.index)
    d.axhline(0, color=RULE, lw=.6)
    for n in macro.index:
        x, y = em[n], macro.share[n] * 100
        if sig[n]:
            for y_a, y_b in [(macro.lo[n] * 100, y - 2.1), (y + 2.1, macro.hi[n] * 100)]:   # CI whisker, broken around the badge
                d.plot([x, x], [y_a, y_b], color=ccol[n], lw=.8, alpha=.8, zorder=2)
            d.text(x, y, str(n), zorder=3, **badge(n))
        else:
            d.scatter([x], [y], s=7, color=MUTED, lw=0, zorder=2)
    d.set_xlim(-1.6, 1.2); d.set_ylim(-8, 33); d.set_yticks([0, 10, 20, 30])
    d.set_xlabel('Model emphasis (log2, as Fig. 3b)'); d.set_ylabel('Share of cancer-control\ndifference (%)', linespacing=1.2)

    # f: share by cancer type (rows) and population (columns, ordered by the equal-type share)
    pg.letter(.02, 4.55, 'f')
    order = macro.index.tolist(); K = len(order)
    types = per.groupby('cancer_type').n.first().sort_values(ascending=False)
    rows = [(f'{sx.short(t)} ({n})', per[per.cancer_type == t].set_index('cluster')) for t, n in types.items()]
    rows += [None, ('Cancer types weighted equally', macro.rename(columns=dict())),
             ('All patients weighted equally', pooled.rename(columns=dict(share_of_gap='share', share_lo='lo', share_hi='hi')))]
    R = len(rows)
    e = pg.ax(1.62, 4.86, 4.70, .14 * R, panel='f')
    cmap = LinearSegmentedColormap.from_list('share', [CONTROL, '#FFFFFF', SPECTRA])
    out = []
    for i, r in enumerate(rows):
        if r is None:
            continue
        name, t = r
        e.text(-.7, i, name, ha='right', va='center', fontsize=5.6)
        for j, n in enumerate(order):
            v = float(t.share[n]); s_ = bool(t.lo[n] > 0 or t.hi[n] < 0)
            e.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=cmap(.5 + np.clip(v, -.4, .4) / .8), ec='white', lw=.6))
            e.text(j, i, f'{round(v * 100) + 0:d}', ha='center', va='center', fontsize=5.0, fontweight='bold' if s_ else 'normal',
                   color='white' if abs(v) > .25 else INK)
            out.append(dict(row=name, cluster=n, share=v, lo=float(t.lo[n]), hi=float(t.hi[n]), ci_excludes_zero=s_))
    for j, n in enumerate(order):
        e.text(j, -1.15, str(n), **badge(n))
    e.set_xlim(-.5, K - .5); e.set_ylim(R - .5, -1.7); e.axis('off')
    e.text((K - 1) / 2, R - .2, 'Population (numbered as in Fig. 3), ordered by share with cancer types weighted equally', ha='center', va='top', fontsize=5.8)
    cb = pg.ax(6.45, 4.86 + .14 * 1, .07, .14 * (R - 2), panel='f_cbar')
    cb.imshow(np.linspace(.4, -.4, 100)[:, None], aspect='auto', cmap=cmap, vmin=-.4, vmax=.4, extent=(0, 1, -40, 40))
    cb.set_xticks([]); cb.yaxis.tick_right(); cb.set_yticks([-40, 0, 40]); cb.set_yticklabels(['≤−40', '0', '≥40'], fontsize=5.4)
    cb.set_ylabel('Share (%)', fontsize=5.6); cb.yaxis.set_label_position('right')
    pd.DataFrame(out).to_csv(sx.ROOT / 'supplementary/SupplementaryFig4_population_shapley_source.csv', index=False)


def share_vs_removal(pg):
    """e (moved from main Fig. 4e; Supp Fig 4 panels e/f swapped to match citation order, ): for each population in each cancer type, its Shapley share of the cancer-control
    difference against the change in AUROC when it is removed, relative to matched random removal.
    Source: robustness/population_dependencies (analyze.py)."""
    from scipy.stats import spearmanr
    pts = pd.read_csv(sx.REPO / 'analyses/cancer_specific_dependencies_20261203/attribution_vs_ablation_points.csv')
    rho = spearmanr(pts.shapley_share, -pts.auroc_loss_vs_random)
    nty = pd.read_csv(sx.REPO / 'analyses/population_shapley_20261202/gap_share_per_cancer_type_ci.csv').groupby('cancer_type').n.first().sort_values(ascending=False)
    pg.letter(5.02, 2.50, 'e')
    f = pg.ax(5.62, 2.68, 1.30, 1.40, panel='e')
    for t in nty.index:
        g = pts[pts.cancer_type == t]
        f.scatter(g.shapley_share * 100, -g.auroc_loss_vs_random, s=5, color=sx.CANCER_COL.get(t, RULE), lw=0, alpha=.9, label=sx.short(t))
    f.axhline(0, color=RULE, lw=.6); f.axvline(0, color=RULE, lw=.6)
    f.set_xlim(-13, 52); f.set_xticks([0, 20, 40]); f.set_ylim(-.105, .065); f.set_yticks([-.08, -.04, 0, .04])
    f.set_xlabel('Share of cancer-control\ndifference in one type (%)', linespacing=1.2)
    f.set_ylabel('Change in AUROC on removal\n(relative to random cells)', linespacing=1.2)
    f.text(.97, .97, f'Spearman ρ = {rho.correlation:.2f}'.replace('-', '−'), transform=f.transAxes, ha='right', va='top', fontsize=5.4)   # colours by cancer type as Fig. 2b (no legend)
    pts.assign(auroc_change_minus_random=-pts.auroc_loss_vs_random).drop(columns='auroc_loss_vs_random').to_csv(
        sx.ROOT / 'supplementary/SupplementaryFig4_share_vs_removal_source.csv', index=False)


if __name__ == '__main__':
    build()
