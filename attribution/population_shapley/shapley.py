"""Stage 1: Shapley values over the 23 atlas cell populations, removal game, per seed logit (inference only).

v_s(S) = logit of sealed seed s on the bag restricted to the cells of populations in S (empty S = summary token only).
Antithetic permutation sampling; rounds of 16 permutations + their reverses; stop when every population's standard error
is <=0.05 logit for all three seeds (min 32, max 256 permutations; BF16, see runs/.../precision_decision.json). Efficiency sum(phi) = v(full) - v(empty) holds exactly.
Usage: python shapley.py [--limit N] [--fp32|--bf16]
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
from shap_common import (RUN, SEEDS, NCLUST, Bags, batch_logits, load_models, setup_torch, utc, write)

SE_TARGET, MIN_PERM, MAX_PERM, ROUND = .05, 32, 256, 16


def population_shapley(models, x, clusters, rng, bf16=False, se_target=SE_TARGET, min_perm=MIN_PERM, max_perm=MAX_PERM):
    players = np.unique(clusters); p = len(players)
    members = [np.flatnonzero(clusters == k) for k in players]
    full_key = (1 << p) - 1
    values = {s: {} for s in models}

    def evaluate(keys):
        new = [k for k in keys if k not in values[SEEDS[0]]]
        if not new:
            return
        subsets = [np.sort(np.concatenate([members[j] for j in range(p) if k >> j & 1])) if k else np.array([], int) for k in new]
        for s, m in models.items():
            for k, v in zip(new, batch_logits(m, x, subsets, bf16=bf16)):
                values[s][k] = float(v)

    evaluate([0, full_key])
    if p == 1:
        phi = {s: np.array([values[s][full_key] - values[s][0]]) for s in models}
        se = {s: np.zeros(1) for s in models}
        return players, phi, se, 0, values
    marg = {s: [] for s in models}; perms = []
    while True:
        batch = []
        for _ in range(ROUND):
            pi = rng.permutation(p); batch += [pi, pi[::-1]]
        keys = set()
        for pi in batch:
            k = 0
            for j in pi[:-1]:
                k |= 1 << int(j); keys.add(k)
        evaluate(sorted(keys))
        for pi in batch:
            for s in models:
                row = np.empty(p); k = 0; prev = values[s][0]
                for j in pi:
                    k |= 1 << int(j); cur = values[s][k]; row[j] = cur - prev; prev = cur
                marg[s].append(row)
        perms += batch
        n = len(perms)
        se = {}
        for s in models:
            a = np.asarray(marg[s]); pair = (a[0::2] + a[1::2]) / 2
            se[s] = pair.std(axis=0, ddof=1) / np.sqrt(len(pair))
        if (n >= min_perm and max(v.max() for v in se.values()) <= se_target) or n >= max_perm:
            break
    phi = {s: np.asarray(marg[s]).mean(axis=0) for s in models}
    for s in models:
        assert abs(phi[s].sum() - (values[s][full_key] - values[s][0])) < 1e-6
    return players, phi, se, n, values


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int); ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--rng', type=int, default=20261202); ap.add_argument('--outdir', default=str(RUN / 'donors'))
    ap.add_argument('--donors', nargs='*')
    a = ap.parse_args()
    setup_torch(); models, mean, scale, _ = load_models(); bags = Bags()
    out = __import__('pathlib').Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    donors = bags.donors.donor_id.tolist()
    if a.donors:
        donors = [d for d in donors if d in set(a.donors)]
    if a.limit:
        donors = donors[:a.limit]
    t0 = time.time()
    for i, d in enumerate(donors, 1):
        dest = out / f'{d}.parquet'
        if dest.exists():
            continue
        x, cl, _ = bags.get(d, mean, scale)
        rng = np.random.default_rng([a.rng, bags.donors.index[bags.donors.donor_id == d][0]])
        t = time.time()
        players, phi, se, n, values = population_shapley(models, x, cl, rng, bf16=a.bf16)
        rows = []
        for s in models:
            for j, k in enumerate(players):
                rows.append(dict(donor_id=d, seed=s, cluster=int(k), phi=phi[s][j], se=se[s][j], n_cells=int((cl == k).sum()),
                                 n_perm=n, v_full=values[s][(1 << len(players)) - 1], v_empty=values[s][0],
                                 seconds=time.time() - t, n_coalitions=len(values[s])))
        tmp = dest.with_suffix('.partial'); pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.replace(dest)
        write(RUN / 'status.json', dict(stage='shapley', completed=i, total=len(donors), elapsed_s=time.time() - t0, updated=utc()))
        print(f'{i}/{len(donors)} {len(players)} players n_perm={n} {time.time() - t:.1f}s', flush=True)
    write(RUN / 'status.json', dict(stage='shapley_complete', total=len(donors), elapsed_s=time.time() - t0, updated=utc(),
                                    precision='bf16' if a.bf16 else 'fp32', se_target=SE_TARGET, min_perm=MIN_PERM, max_perm=MAX_PERM))


if __name__ == '__main__':
    main()
