"""Inference: cancer-specific cellular dependencies.

Locked-model inference only (sealed 3-seed full refit, BF16 as for official scoring), all 757 primary test patients.
Per patient, scored subsets of the primary-group bag:
  base                  all model-input cells (replay checked against the saved ensemble probability)
  remove_cl{k}          every cell of display cluster k removed (k = 1..23); matched random: the same number of the
                        patient's other cells removed (5 fixed-seed draws). As the registered cluster removal
                        (robustness/cluster_removal.py): a cluster that is the whole bag keeps its
                        lowest-relevance cell; absent cluster -> not scored (equals base).
  keep_top{10,50,100}   only the k highest positive-relevance cells kept (ensemble relevance rank, as Fig. 4d)
  keep_mass90           only the mass-90 cells kept
                        matched random: the same number of randomly chosen cells kept (5 draws)
Masked padding = physical removal (verified in population_shapley preflight). BF16 logits depend slightly on batch
composition; the full bag is scored alone for the replay check and the in-batch difference is recorded (base_batch_noise_logit). Output: one parquet per donor, long format,
per-seed logits (runs/..., private). Aggregation: analyze.py.
"""
from pathlib import Path
import sys, time, json
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'attribution/population_shapley'))
from shap_common import ATTR, SEEDS, Bags, batch_logits, load_models, setup_torch, utc, write  # noqa: E402

RUN = REPO / 'runs/cancer_specific_dependencies_20261203'; (RUN / 'donors').mkdir(parents=True, exist_ok=True)
DRAWS = 5; KEEP_K = (10, 50, 100)


def main():
    setup_torch(); models, mean, scale, lock = load_models(); bags = Bags()
    rel = pd.read_parquet(ATTR / 'all_cells.parquet', columns=['donor_id', 'slide_id', 'source_row', 'relevance', 'positive_rank', 'mass90'])
    rel = {d: g for d, g in rel.groupby('donor_id', sort=False)}
    donors = bags.donors.reset_index(drop=True)
    write(RUN / 'registration.json', dict(created_utc=utc(), patients=len(donors), seeds=SEEDS, draws=DRAWS, keep_k=list(KEEP_K), precision='bf16',
                                          model_lock=str(lock.get('created_utc', '')), note=__doc__))
    max_replay = 0.
    for i, d in enumerate(donors.itertuples()):
        dest = RUN / 'donors' / f'{d.donor_id}.parquet'
        if dest.exists():
            continue
        t0 = time.time()
        x, cl, key = bags.get(d.donor_id, mean, scale); n = len(x)
        r = key.merge(rel[d.donor_id], on=['slide_id', 'source_row'], how='left', validate='one_to_one'); assert r.relevance.notna().all()
        relv = r.relevance.to_numpy(); prank = r.positive_rank.to_numpy(); m90 = r.mass90.to_numpy().astype(bool)
        allidx = np.arange(n); subsets, meta = [allidx], [('base', 'targeted', -1, n)]
        for k in range(1, 24):
            tgt = np.flatnonzero(cl == k)
            if len(tgt) == 0:
                continue
            if len(tgt) >= n:
                tgt = tgt[np.argsort(relv[tgt])][1:]
            keep = np.setdiff1d(allidx, tgt); subsets.append(keep); meta.append((f'remove_cl{k}', 'targeted', -1, len(tgt)))
            non = keep; m_ = min(len(tgt), len(non) - 1) if len(non) > 1 else 0
            for dr in range(DRAWS):
                drop = np.random.default_rng([20261203, dr, i, k]).choice(non, size=m_, replace=False) if m_ > 0 else np.array([], int)
                subsets.append(np.setdiff1d(allidx, drop)); meta.append((f'remove_cl{k}', 'random', dr, m_))
        for j, (name, sel) in enumerate([(f'keep_top{k}', (prank >= 1) & (prank <= k)) for k in KEEP_K] + [('keep_mass90', m90)]):
            keep = np.flatnonzero(sel)
            if len(keep) == 0:
                keep = np.array([int(np.argmax(relv))])
            subsets.append(keep); meta.append((name, 'targeted', -1, len(keep)))
            for dr in range(DRAWS):
                subsets.append(np.sort(np.random.default_rng([20261203, 100 + j, dr, i]).choice(allidx, size=len(keep), replace=False)))
                meta.append((name, 'random', dr, len(keep)))
        tab = pd.DataFrame(meta, columns=['condition', 'kind', 'draw', 'n_cells_changed'])
        batch_noise = 0.
        for s, m in models.items():
            v = batch_logits(m, x, subsets, bf16=True)
            single = float(batch_logits(m, x, [allidx], bf16=True)[0])   # replay: full bag scored alone, as in official scoring
            batch_noise = max(batch_noise, abs(v[0] - single)); v[0] = single; tab[f'logit_{s}'] = v
        tab['n_kept'] = [len(s_) for s_ in subsets]
        p = 1 / (1 + np.exp(-tab[[f'logit_{s}' for s in SEEDS]].to_numpy())); tab['prob'] = p.mean(1)
        tab['base_batch_noise_logit'] = batch_noise   # BF16 numerics depend on batch composition; size recorded per donor
        err = abs(tab.prob.iloc[0] - d.probability); max_replay = max(max_replay, err); assert err <= 1e-5, (d.donor_id, err)
        tab.insert(0, 'donor_id', d.donor_id); tab['seconds'] = time.time() - t0
        tmp = dest.with_suffix('.partial'); tab.to_parquet(tmp, index=False); tmp.replace(dest)
        if (i + 1) % 25 == 0:
            print(i + 1, d.donor_id, f'{time.time() - t0:.1f}s', len(subsets), 'subsets', flush=True)
            write(RUN / 'status.json', dict(updated_utc=utc(), done=sum(1 for _ in (RUN / 'donors').glob('*.parquet')), total=len(donors), max_replay=max_replay))
    write(RUN / 'status.json', dict(updated_utc=utc(), done=len(list((RUN / 'donors').glob('*.parquet'))), total=len(donors), complete=True, max_replay=max_replay))
    print('done')


if __name__ == '__main__':
    main()
