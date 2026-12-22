"""Joint population removal: clusters 5, 10, 15 and 18 together, the four
populations with the largest cancer-type-balanced Shapley share of the cancer-control difference.

Locked-model inference only (sealed 3-seed full refit, BF16 as for official scoring), all 757 primary test patients, same
loaders and conventions as run.py:
  base            all model-input cells (replay checked against the saved ensemble probability; scored alone)
  remove_joint4   every cell of clusters 5, 10, 15 and 18 removed; matched random: the same number of the patient's cells,
                  drawn from the whole bag, removed (5 fixed-seed draws; the four populations are often most of the bag, so
                  drawing only from the other cells could not match the size). If the four clusters are the whole bag, the lowest-relevance cell is
                  kept (as run.py); patients with none of the four are not scored (equal base).
  keep_joint4     only the cells of the four clusters kept; matched random: the same number of randomly chosen cells kept
                  (5 draws). Patients with none of the four are not scored (equal base).
Output: runs/joint_population_removal_20261203/donors/<donor>.parquet (private). Aggregation: analyze_joint.py."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'attribution/population_shapley'))
from shap_common import ATTR, SEEDS, Bags, batch_logits, load_models, setup_torch, utc, write  # noqa: E402

RUN = REPO / 'runs/joint_population_removal_20261203'; (RUN / 'donors').mkdir(parents=True, exist_ok=True)
DRAWS = 5; JOINT = (5, 10, 15, 18)


def main():
    setup_torch(); models, mean, scale, lock = load_models(); bags = Bags()
    rel = pd.read_parquet(ATTR / 'all_cells.parquet', columns=['donor_id', 'slide_id', 'source_row', 'relevance'])
    rel = {d: g for d, g in rel.groupby('donor_id', sort=False)}
    donors = bags.donors.reset_index(drop=True)
    write(RUN / 'registration.json', dict(created_utc=utc(), patients=len(donors), seeds=SEEDS, draws=DRAWS, clusters=list(JOINT),
                                          precision='bf16', model_lock=str(lock.get('created_utc', '')), note=__doc__))
    max_replay = 0.
    for i, d in enumerate(donors.itertuples()):
        dest = RUN / 'donors' / f'{d.donor_id}.parquet'
        if dest.exists():
            continue
        t0 = time.time()
        x, cl, key = bags.get(d.donor_id, mean, scale); n = len(x)
        r = key.merge(rel[d.donor_id], on=['slide_id', 'source_row'], how='left', validate='one_to_one'); assert r.relevance.notna().all()
        relv = r.relevance.to_numpy(); allidx = np.arange(n)
        subsets, meta = [allidx], [('base', 'targeted', -1, n)]
        tgt = np.flatnonzero(np.isin(cl, JOINT))
        if len(tgt):
            rem = tgt[np.argsort(relv[tgt])][1:] if len(tgt) >= n else tgt
            keep = np.setdiff1d(allidx, rem); subsets.append(keep); meta.append(('remove_joint4', 'targeted', -1, len(rem)))
            m_ = min(len(rem), n - 1)   # the four populations are often most of the bag: draw random cells from the whole bag
            for dr in range(DRAWS):
                drop = np.random.default_rng([20261203, 200, dr, i]).choice(allidx, size=m_, replace=False) if m_ > 0 else np.array([], int)
                subsets.append(np.setdiff1d(allidx, drop)); meta.append(('remove_joint4', 'random', dr, m_))
            subsets.append(tgt); meta.append(('keep_joint4', 'targeted', -1, len(tgt)))
            for dr in range(DRAWS):
                subsets.append(np.sort(np.random.default_rng([20261203, 300, dr, i]).choice(allidx, size=len(tgt), replace=False)))
                meta.append(('keep_joint4', 'random', dr, len(tgt)))
        tab = pd.DataFrame(meta, columns=['condition', 'kind', 'draw', 'n_cells_changed'])
        batch_noise = 0.
        for s, m in models.items():
            v = batch_logits(m, x, subsets, bf16=True)
            single = float(batch_logits(m, x, [allidx], bf16=True)[0])
            batch_noise = max(batch_noise, abs(v[0] - single)); v[0] = single; tab[f'logit_{s}'] = v
        tab['n_kept'] = [len(s_) for s_ in subsets]; tab['n_cells'] = n
        p = 1 / (1 + np.exp(-tab[[f'logit_{s}' for s in SEEDS]].to_numpy())); tab['prob'] = p.mean(1)
        tab['base_batch_noise_logit'] = batch_noise
        err = abs(tab.prob.iloc[0] - d.probability); max_replay = max(max_replay, err); assert err <= 1e-5, (d.donor_id, err)
        tab.insert(0, 'donor_id', d.donor_id); tab['seconds'] = time.time() - t0
        tmp = dest.with_suffix('.partial'); tab.to_parquet(tmp, index=False); tmp.replace(dest)
        if (i + 1) % 50 == 0:
            print(i + 1, f'{time.time() - t0:.1f}s', flush=True)
            write(RUN / 'status.json', dict(updated_utc=utc(), done=sum(1 for _ in (RUN / 'donors').glob('*.parquet')), total=len(donors), max_replay=max_replay))
    write(RUN / 'status.json', dict(updated_utc=utc(), done=len(list((RUN / 'donors').glob('*.parquet'))), total=len(donors), complete=True, max_replay=max_replay))
    print('done')


if __name__ == '__main__':
    main()
