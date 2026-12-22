"""Stage 2: choose the per-cell method by agreement with population Shapley (label-blind sample of 100 test patients).

`ig`     : IG-zero (reference = every cell at the standardized training mean), logit target, adaptive Gauss-Legendre
           32/64/128 nodes with the registered completeness check (methods.adaptive_ig), FP32, per seed.
`select` : per patient and seed, Pearson r between each method's per-cluster summed cell relevance and Shapley phi;
           criterion = mean r over patients and seeds (ties within 0.02 -> faster method). Labels are never read.
"""
import importlib.util
import sys
import time
import numpy as np
import pandas as pd
import torch
from shap_common import ATTR, OUT, REPO, RUN, SEEDS, Bags, load_models, setup_torch, utc, write

SAMPLE = RUN / 'stage2_sample.csv'


def sample():
    if not SAMPLE.exists():
        d = pd.read_csv(ATTR / 'donors.csv', dtype={'donor_id': str}, usecols=['donor_id'])
        pick = np.random.default_rng(20261203).choice(d.donor_id.to_numpy(), 100, replace=False)
        pd.DataFrame(dict(donor_id=sorted(pick))).to_csv(SAMPLE, index=False)
    return pd.read_csv(SAMPLE, dtype={'donor_id': str}).donor_id.tolist()


def ig():
    spec = importlib.util.spec_from_file_location('m', REPO / 'attribution/methods/attnlrp.py')
    methods = importlib.util.module_from_spec(spec); spec.loader.exec_module(methods)
    setup_torch(); models, mean, scale, _ = load_models(); bags = Bags()
    out = RUN / 'ig'; out.mkdir(exist_ok=True)
    for i, d in enumerate(sample(), 1):
        dest = out / f'{d}.parquet'
        if dest.exists():
            continue
        x, cl, key = bags.get(d, mean, scale); x = x[None]; mask = torch.ones(x.shape[:2], dtype=torch.bool, device='cuda')
        t = time.time(); tab = key.copy(); tab['cluster'] = cl; diag = []
        for s, m in models.items():
            vals, info = methods.adaptive_ig(m, x, mask, torch.zeros_like(x), target='logit')
            tab[f'ig_{s}'] = vals
            last = info['attempts'][-1]
            diag.append(dict(seed=s, converged=info['converged'], nodes=last['nodes'], residual=last['residual'],
                             completeness=last['completeness_passed'], score=last['score'], reference_score=last['reference_score']))
        tab['seconds'] = time.time() - t
        tmp = dest.with_suffix('.partial'); tab.to_parquet(tmp, index=False); tmp.replace(dest)
        pd.DataFrame(diag).assign(donor_id=d).to_csv(out / f'{d}_diag.csv', index=False)
        print(i, d, f'{time.time() - t:.1f}s', [(q['nodes'], round(q['residual'], 3)) for q in diag], flush=True)


def select():
    ids = sample()
    phi = pd.concat([pd.read_parquet(RUN / 'donors' / f'{d}.parquet') for d in ids])
    lrp_rows = []
    for d in ids:
        a = pd.read_parquet(ATTR / 'donors' / f'{d}.parquet', columns=['slide_id', 'source_row'] + [f'logit_relevance_{s}' for s in SEEDS])
        g = pd.read_parquet(RUN / 'ig' / f'{d}.parquet')
        g = g.merge(a, on=['slide_id', 'source_row'], how='left', validate='one_to_one'); assert g[f'logit_relevance_{SEEDS[0]}'].notna().all()
        for s in SEEDS:
            agg = g.groupby('cluster')[[f'ig_{s}', f'logit_relevance_{s}']].sum()
            p = phi[(phi.donor_id == d) & (phi.seed == s)].set_index('cluster').phi.reindex(agg.index)
            assert p.notna().all()
            lrp_rows.append(dict(donor_id=d, seed=s, r_attnlrp=np.corrcoef(agg[f'logit_relevance_{s}'], p)[0, 1],
                                 r_ig=np.corrcoef(agg[f'ig_{s}'], p)[0, 1], ig_seconds=float(g.seconds.iloc[0]) / 3))
    r = pd.DataFrame(lrp_rows)
    summ = dict(r_attnlrp=float(r.r_attnlrp.mean()), r_ig=float(r.r_ig.mean()))
    if abs(summ['r_ig'] - summ['r_attnlrp']) <= .02:
        winner = 'attnlrp'  # already computed for all patients, i.e. faster
    else:
        winner = 'ig_zero_logit' if summ['r_ig'] > summ['r_attnlrp'] else 'attnlrp'
    r.to_csv(RUN / 'stage2_agreement_private.csv', index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(created_utc=utc(), patients=len(ids), seeds=SEEDS, criterion='mean within-patient Pearson r (per-cluster summed relevance vs Shapley phi)',
               **summ, per_seed={str(s): dict(r_attnlrp=float(r[r.seed == s].r_attnlrp.mean()), r_ig=float(r[r.seed == s].r_ig.mean())) for s in SEEDS},
               median_r_attnlrp=float(r.r_attnlrp.median()), median_r_ig=float(r.r_ig.median()), winner=winner, labels_read=False)
    write(RUN / 'selection.json', rec); write(OUT / 'stage2_selection.json', rec); print(rec)


if __name__ == '__main__':
    {'ig': ig, 'select': select}[sys.argv[1]]()
