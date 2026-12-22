"""Stage 0 preflight: replay, mask/padding equivalence, empty-bag constant, timing extrapolation."""
import time
import numpy as np
import torch
from shap_common import (RUN, SEEDS, Bags, batch_logits, load_models, saved_logits, setup_torch, utc, write, sha, FULL, TEST, ATTR, LEIDEN)
from shapley import population_shapley

setup_torch(); models, mean, scale, lock = load_models(); bags = Bags(); saved = saved_logits()
rng = np.random.default_rng(20261202)
donors = bags.donors.donor_id.to_numpy()
pick = rng.choice(donors, 10, replace=False)
rep = dict(created_utc=utc(), donors_checked=list(map(str, range(10))), replay_bf16_max=0., fp32_vs_saved_max=0., pad_equiv_fp32_max=0.,
           pad_equiv_bf16_max=0.)
for d in pick:
    x, cl, _ = bags.get(d, mean, scale)
    for s, m in models.items():
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            lb = float(m(x[None], torch.ones(1, len(x), dtype=torch.bool, device='cuda'))['logits'].float()[0])
        rep['replay_bf16_max'] = max(rep['replay_bf16_max'], abs(lb - saved[s][d]))
        with torch.no_grad():
            lf = float(m(x[None], torch.ones(1, len(x), dtype=torch.bool, device='cuda'))['logits'][0])
        rep['fp32_vs_saved_max'] = max(rep['fp32_vs_saved_max'], abs(lf - saved[s][d]))
        players = np.unique(cl)
        subs = [np.flatnonzero(np.isin(cl, rng.choice(players, rng.integers(1, len(players) + 1), replace=False))) for _ in range(6)]
        subs += [np.arange(len(x))]
        for prec in ('fp32', 'bf16'):
            padded = batch_logits(m, x, subs, bf16=prec == 'bf16')
            for s_, v in zip(subs, padded):
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=prec == 'bf16'):
                    single = float(m(x[torch.as_tensor(s_, device='cuda')][None], torch.ones(1, len(s_), dtype=torch.bool, device='cuda'))['logits'].float()[0])
                rep[f'pad_equiv_{prec}_max'] = max(rep[f'pad_equiv_{prec}_max'], abs(single - v))
empty = {s: [float(batch_logits(m, x, [np.array([], int)])[0]) for _ in range(3)] for s, m in models.items()}
rep['empty_logit'] = {str(s): v[0] for s, v in empty.items()}
assert all(np.isfinite(v).all() and len(set(v)) == 1 for v in empty.values())
assert rep['replay_bf16_max'] <= 1e-4, rep
assert rep['pad_equiv_fp32_max'] <= 1e-4, rep

# timing on 6 donors spanning bag size; extrapolate with predicted permutations for the SE target
n_cells = {d: len(bags.cache.indices[bags.primary[d]][0]) + sum(len(i) for i in bags.cache.indices[bags.primary[d]][1:]) for d in donors}
q = sorted(donors, key=n_cells.get); tim = []
for d in [q[int(f * (len(q) - 1))] for f in (.1, .3, .5, .6, .8, .95)]:
    x, cl, _ = bags.get(d, mean, scale)
    for prec in ('fp32', 'bf16'):
        torch.cuda.synchronize(); t = time.time()
        players, phi, se, n, values = population_shapley(models, x, cl, np.random.default_rng(1), bf16=prec == 'bf16', min_perm=32, max_perm=32)
        torch.cuda.synchronize(); dt = time.time() - t
        need = min(512, max(32, int(np.ceil(32 * (max(v.max() for v in se.values()) / .05) ** 2))))
        tim.append(dict(n_cells=len(x), players=len(players), precision=prec, seconds_32=dt, maxse_32=float(max(v.max() for v in se.values())), predicted_perm=need,
                        predicted_seconds=dt * need / 32))
        print(tim[-1], flush=True)
import pandas as pd
T = pd.DataFrame(tim)
for prec in ('fp32', 'bf16'):
    rep[f'extrapolated_hours_{prec}'] = float(T[T.precision == prec].predicted_seconds.mean() * 757 / 3600)
rep['timing'] = tim
rep['inputs_sha256'] = {str(p): sha(p) for p in [FULL / 'model_lock.json', ATTR / 'all_cells.parquet', ATTR / 'mass90_leiden/pool_cluster_all_cells.npy',
                                                 LEIDEN / 'cluster_display_numbers.csv'] + [TEST / f'private_seed_{s}_group_predictions.csv' for s in SEEDS]}
rep['precision_choice'] = 'fp32' if rep['extrapolated_hours_fp32'] <= 12 else 'bf16'
write(RUN / 'preflight.json', rep)
print({k: v for k, v in rep.items() if k not in ('timing', 'inputs_sha256')})
