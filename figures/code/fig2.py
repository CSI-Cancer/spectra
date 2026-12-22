"""Figure 2 - detection on the held-out test cohort: pooled ROC, per-cancer ROCs, and every patient's score."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import sx
from sx import INK, RULE, SPECTRA
from figS1 import draw_strip

TYPES = ['Lung', 'Pancreatic', 'Breast', 'UTUC', 'Bladder', 'Prostate', 'MM, SMM and MGUS']
FULL = {'UTUC': 'Upper Tract Urothelial Carcinoma', 'MM, SMM and MGUS': 'Multiple Myeloma'}


def build():
    sx.style()
    pg = sx.Page(7.0, 6.0)
    p = sx.primary_predictions()

    # a: pooled ROC
    pg.letter(.02, .04, 'a')
    a = pg.ax(.55, .25, 1.9, 1.9, panel='a')
    f, t, auc = sx.roc(p.label, p.score)
    a.step(f * 100, t * 100, where='post', color=SPECTRA, lw=1.6, label='All cancers pooled')
    # macro ROC: vertical average over the 8 cancer types with >=10 test patients of each type's ROC against the same 44 controls
    # (all types share the controls, so the false-positive steps coincide; the area equals the mean per-type AUROC)
    from sklearn.metrics import roc_curve
    mtypes = [t_ for t_, n_ in p[p.label.eq(1)].cancer_types.value_counts().items() if n_ >= 10]; assert len(mtypes) == 8
    grid = np.linspace(0, 1, 2001); tprs = []
    for t_ in mtypes:
        g = p[p.label.eq(0) | p.cancer_types.eq(t_)]; ff, tt, _ = roc_curve(g.label, g.score, drop_intermediate=False)
        tprs.append(np.array([tt[np.searchsorted(ff, x, side='right') - 1] for x in grid]))
    mt = np.mean(tprs, 0)
    a.plot(grid * 100, mt * 100, color='#C96F2C', lw=1.2, ls=(0, (3, 1.5)), label='Macro average, 8 cancer types')
    pd.DataFrame(dict(false_positive_rate=grid, macro_sensitivity=mt)).to_csv(sx.ROOT / 'figure2/macro_roc_source.csv', index=False)
    a.plot([0, 100], [0, 100], color=RULE, lw=.6, ls=(0, (2, 2)))
    a.set_xlim(0, 100); a.set_ylim(0, 100); a.set_xticks([0, 50, 100]); a.set_yticks([0, 50, 100]); a.set_aspect('equal')
    a.set_xlabel('False-positive rate (%)'); a.set_ylabel('Sensitivity (%)')
    # 95% CIs: shared-control stratified bootstrap, audited reporting types (robustness/population_dependencies/auroc_ci.py)
    ci = pd.read_csv(sx.REPO / 'analyses/cancer_specific_dependencies_20261203/spectra_auroc_ci.csv').set_index('metric')
    assert abs(ci.loc['pooled', 'auroc'] - auc) < 1e-9
    fmt = lambda k: f"{ci.loc[k, 'auroc']:.2f} ({ci.loc[k, 'lo']:.2f}–{ci.loc[k, 'hi']:.2f})"
    from matplotlib.lines import Line2D as L2
    a.legend(handles=[L2([], [], color=SPECTRA, lw=1.6, label=f"All cancers pooled\n{fmt('pooled')}"),
                      L2([], [], color='#C96F2C', lw=1.2, ls=(0, (3, 1.5)), label=f"Macro average, 8 types\n{fmt('macro')}")],
             loc='lower right', fontsize=5.8, handlelength=1.8, labelspacing=.7, borderaxespad=.3, title='AUROC (95% CI)', title_fontsize=5.8, frameon=False)

    # b: per-cancer ROCs
    pg.letter(2.95, .04, 'b')
    b = pg.ax(3.45, .25, 1.9, 1.9, panel='b')
    hs = []
    for tname in TYPES:
        key = FULL.get(tname, tname)
        g = p[p.label.eq(0) | p.cancer_types.eq(key)]
        ff, tt, au = sx.roc(g.label, g.score); col = sx.CANCER_COL[key]
        b.step(ff * 100, tt * 100, where='post', color=col, lw=1.1)
        assert abs(ci.loc[key, 'auroc'] - au) < 1e-9
        hs.append(Line2D([], [], color=col, lw=1.6, label=f'{tname}  {fmt(key)}'))
    b.plot([0, 100], [0, 100], color=RULE, lw=.6, ls=(0, (2, 2)))
    b.set_xlim(0, 100); b.set_ylim(0, 100); b.set_xticks([0, 50, 100]); b.set_yticks([0, 50, 100]); b.set_aspect('equal')
    b.set_xlabel('False-positive rate (%)'); b.set_ylabel('Sensitivity (%)')
    b.legend(handles=hs, loc='center left', bbox_to_anchor=(1.04, .5), fontsize=5.6, handlelength=1.1, labelspacing=.55, borderaxespad=0,
             title='AUROC (95% CI), each against\nthe same 44 controls', title_fontsize=5.6)

    # c: every patient
    draw_strip(pg, 1.55, 2.95, 5.30, 2.65, letter_xy=(.02, 2.55), table=False, letter='c', legend_xy='top', show_n=True)
    sx.export(pg, 'figure2', 'Figure2', row_groups=[['a', 'b']])
    p[['label', 'cancer_types', 'score', 'called90', 'called95']].sort_values(['cancer_types', 'score']).to_csv(sx.ROOT / 'figure2/patient_scores_deidentified_source.csv', index=False)


if __name__ == '__main__':
    build()
