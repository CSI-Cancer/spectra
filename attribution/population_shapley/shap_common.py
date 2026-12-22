"""Shared loading for population Shapley (). Inference only on the sealed full-refit models."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'model/pipeline'))
from common import read, write, sha, utc  # noqa: E402,F401
from runtime import Cache, model_for  # noqa: E402

ATTR = REPO / 'runs/figure3_locked6_attribution_20261111'
LEIDEN = REPO / 'analyses/figure3_locked6_attribution_20261111/leiden'
FULL = REPO / 'runs/reference_control_full_refit_20261110'
TEST = REPO / 'runs/reference_control_test_20261110_v1a'
RUN = REPO / 'runs/population_shapley_20261202'
OUT = REPO / 'analyses/population_shapley_20261202'
SEEDS = [17, 29, 43]
NCLUST = 23


def setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.20)


def load_models():
    lock = read(FULL / 'model_lock.json')
    assert sha(lock['normalizer']) == lock['normalizer_sha256']
    models = {}
    for s in SEEDS:
        m = lock['models'][str(s)]
        assert sha(m['checkpoint']) == m['checkpoint_sha256'], s
        net = model_for('transformer', 'd6_do04_lr2e4').cuda().eval()
        net.load_state_dict(torch.load(m['checkpoint'], map_location='cpu', weights_only=False)['model'], strict=True)
        for p in net.parameters():
            p.requires_grad_(False)
        models[s] = net
    with np.load(lock['normalizer']) as z:
        mean, scale = [torch.tensor(z[k], device='cuda') for k in ['mean', 'scale']]
    return models, mean, scale, lock


def saved_logits():
    out = {}
    for s in SEEDS:
        d = pd.read_csv(TEST / f'private_seed_{s}_group_predictions.csv', dtype={'donor_id': str}, float_precision='round_trip')
        out[s] = d[d.primary_evaluation.astype(str) == 'True'].set_index('donor_id').logit
    return out


class RawCache(Cache):
    """runtime.Cache, authenticating the raw-Z512 caches (stat) and selection indices (SHA) that form the model input.
    Local source-parquet copies were after SHA verification against the read-only originals
    (spectra_data/storage/deleted_source_parquet_20261123_sha256.csv.gz); they are not read here. Bag identity is
    additionally verified by exact replay of every patient's saved full-bag logit."""

    def __init__(self, donors):
        from runtime import ROOT
        donors = set(donors)
        manifest = pd.read_csv(ROOT / 'cohort/all_groups.csv', dtype={'slide_id': str, 'donor_id': str})
        manifest = manifest[manifest.donor_id.isin(donors)]
        assert set(manifest.donor_id) == donors
        receipt = read(ROOT / 'data/cache_receipt.json')['slides']
        self.entries = {}; self.indices = {}; self.raw = {}; self.sources = {}
        for gid, g in manifest.groupby('group_id', sort=True):
            e = g.iloc[0]
            if not bool(e.primary_evaluation):
                continue
            self.entries[gid] = dict(donor_id=e.donor_id, label=int(e.label), cancer_types=e.cancer_types, study=e.study,
                                     primary_evaluation=True, slide_ids=g.slide_id.tolist(),
                                     lengths=[receipt[s]['retained_cells'] for s in g.slide_id])
            self.indices[gid] = [np.load(receipt[s]['indices'], allow_pickle=False).astype(np.int64) for s in g.slide_id]
            for s in g.slide_id:
                r = receipt[s]; self.raw[s] = r['raw_cache']; self.sources[s] = r['source']
                st = Path(r['raw_cache']).stat(); assert [st.st_size, st.st_mtime_ns] == r['raw_cache_stat'], s
                assert sha(r['indices']) == r['indices_sha256'], s
        self.meta = pd.DataFrame.from_dict(self.entries, orient='index')


class Bags:
    """Primary-group bag per test donor, with each cell's display cluster number (1..23)."""

    def __init__(self):
        self.donors = pd.read_csv(ATTR / 'donors.csv', dtype={'donor_id': str}, float_precision='round_trip')
        cells = pd.read_parquet(ATTR / 'all_cells.parquet', columns=['donor_id', 'slide_id', 'source_row'])
        num = pd.read_csv(LEIDEN / 'cluster_display_numbers.csv').set_index('cluster').number
        k = np.load(ATTR / 'mass90_leiden/pool_cluster_all_cells.npy'); assert len(k) == len(cells)
        cells['cluster'] = num.loc[k].to_numpy()
        self.cells = {d: g for d, g in cells.groupby('donor_id', sort=False)}
        self.cache = RawCache(set(self.donors.donor_id))
        self.primary = {e['donor_id']: g for g, e in self.cache.entries.items() if e['primary_evaluation']}
        assert len(self.primary) == len(self.donors) == 757

    def get(self, donor_id, mean, scale):
        b = self.cache.sample(self.primary[donor_id])
        x = ((b['features'].cuda().float() - mean) / scale).half().float()
        key = pd.DataFrame(dict(slide_id=np.repeat(b['slide_ids'], [len(i) for i in b['slide_row_indices']]),
                                source_row=np.concatenate([i.numpy() for i in b['slide_row_indices']])))
        c = key.merge(self.cells[donor_id], on=['slide_id', 'source_row'], how='left', validate='one_to_one')
        assert c.cluster.notna().all() and len(c) == x.shape[0]
        return x, c.cluster.to_numpy().astype(int), key


@torch.no_grad()
def batch_logits(model, x, subsets, token_budget=400_000, bf16=False):
    """Logit of `model` for each subset (array of cell indices) of bag x (N, 512). Subsets are physically gathered
    and right-padded with masked rows; an empty subset gets one masked dummy row (summary token only)."""
    order = np.argsort([len(s) for s in subsets], kind='stable')
    out = np.empty(len(subsets))
    i = 0
    while i < len(order):
        L = max(len(subsets[order[i]]), 1); j = i
        while j < len(order) and (j - i + 1) * max(len(subsets[order[j]]), 1) <= token_budget:
            j += 1
        j = max(j, i + 1); idx = order[i:j]; L = max(max(len(subsets[t]), 1) for t in idx)
        feats = torch.zeros(len(idx), L, x.shape[1], device=x.device)
        mask = torch.zeros(len(idx), L, dtype=torch.bool, device=x.device)
        for r, t in enumerate(idx):
            s = subsets[t]
            if len(s):
                feats[r, :len(s)] = x[torch.as_tensor(s, device=x.device)]; mask[r, :len(s)] = True
        if bf16:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = model(feats, mask)['logits'].float()
        else:
            lg = model(feats, mask)['logits'].float()
        out[idx] = lg.double().cpu().numpy(); i = j
    return out
