"""Supplementary Fig. 8 - cluster 10 cells are larger, with larger nuclei and brighter cytokeratin, in BRCA carriers.

Patient-level means of the image features of each patient's extracted cluster-10 cells (10x, 0.59 um per pixel), per group.
AUROC versus reference controls with stratified bootstrap 95% CI and Benjamini-Hochberg q across all 74 features, as in
analyses/revision_20261117/cell_features/feature_comparisons.csv (exploratory; 8 BRCA carriers).
"""
import numpy as np
import pandas as pd
import sx
from sx import INK, MUTED, RULE, SPECTRA, CONTROL

RUN = sx.REPO / 'runs/revision_20261117/cell_features'
CMP = sx.REPO / 'analyses/revision_20261117/cell_features/feature_comparisons.csv'
GROUPS = [('Reference control', 'Reference\ncontrols', CONTROL), ('Lung work-up control', 'Lung\nwork-up', '#C79A5B'),
          ('BRCA-carrier control', 'BRCA\ncarriers', '#8C3B0C'), ('Cancer', 'Cancers', SPECTRA)]
PX2 = sx.UM_PER_PX['10x'] ** 2
FEATURES = [('cell_area', 'Cell area (µm²)', PX2), ('nucleus_area', 'Nucleus area (µm²)', PX2), ('CK_mean', 'Mean cytokeratin\nintensity (16-bit)', 1.0)]


def patient_means():
    d = pd.concat([pd.read_parquet(f) for f in sorted(RUN.glob('*.parquet')) if f.name != 'selected_cells_private.parquet'], ignore_index=True)
    pp = d.groupby(['donor_id', 'group'])[[f for f, _, _ in FEATURES]].mean().reset_index()
    return pp


def build():
    sx.style()
    pp = patient_means()
    cmp_ = pd.read_csv(CMP)
    n = pp.group.value_counts()
    pg = sx.Page(7.0, 2.32)
    rng = np.random.default_rng(0)
    for j, (feat, label, scale) in enumerate(FEATURES):
        x0 = .55 + j * 2.25
        pg.letter(x0 - .52, .04, 'abc'[j])
        a = pg.ax(x0, .30, 1.70, 1.55, panel='abc'[j])
        # axis to the largest control value or the cancers' 98th percentile; cancer violin drawn on values clipped there
        ymax = 1.08 * max(pp.loc[pp.group != 'Cancer', feat].max(), pp.loc[pp.group == 'Cancer', feat].quantile(.98)) * scale
        for i, (g, _, c1) in enumerate(GROUPS):
            v = pp.loc[pp.group == g, feat].to_numpy() * scale
            if g == 'Cancer':
                vp = a.violinplot(np.minimum(v, ymax), positions=[i], widths=.7, showextrema=False)
                for b in vp['bodies']:
                    b.set_facecolor(c1); b.set_alpha(.55); b.set_edgecolor('none')
            else:
                a.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=7, color=c1, lw=0, alpha=.85, zorder=3)
            a.plot([i - .28, i + .28], [np.median(v)] * 2, color=INK, lw=1.1, zorder=4)
        a.set_ylim(0, ymax); top = ymax
        for i, (g, _, _) in enumerate(GROUPS[1:], start=1):
            r = cmp_[(cmp_.group_a == g) & (cmp_.group_b == 'Reference control') & (cmp_.feature == feat)].iloc[0]
            a.text(i, top, f'{r.AUROC:.2f}', ha='center', va='bottom', fontsize=5.6, fontweight='bold' if g == 'BRCA-carrier control' else 'normal')
        a.text(-.45, top, 'AUROC vs\nreference', ha='left', va='bottom', fontsize=5.2, color=MUTED, linespacing=1.15)
        a.set_xticks(range(len(GROUPS))); a.set_xticklabels([f'{lab}\n(n={n[g]})' for g, lab, _ in GROUPS], fontsize=5.6, linespacing=1.15)
        a.set_xlim(-.55, len(GROUPS) - .45); a.tick_params(axis='x', length=0)
        a.set_ylabel(label, linespacing=1.2)
    sx.export(pg, 'supplementary', 'SupplementaryFig8_cluster10_brca', row_groups=[['a', 'b', 'c']])
    src = pp.drop(columns='donor_id').copy()        # de-identified source data: one row per patient, group and feature means
    for feat, _, scale in FEATURES:
        src[feat] = src[feat] * scale
    src.rename(columns={'cell_area': 'cell_area_um2', 'nucleus_area': 'nucleus_area_um2', 'CK_mean': 'CK_mean_16bit'}).to_csv(
        sx.ROOT / 'supplementary/SupplementaryFig8_source.csv', index=False)


if __name__ == '__main__':
    build()
