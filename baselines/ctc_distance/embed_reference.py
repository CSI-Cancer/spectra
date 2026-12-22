"""Re-embed the BLUE v2 classifier's labelled reference cells with the frozen encoder.

Inference only (no training). Same preprocessing as the BLUE v2 evaluation code
(mask-multiplied /65535 four channels + mask, 75x75) but WITHOUT L2 normalisation, because the
frozen phenotype classifier takes raw model.encode() output. Reference: 2,166 rare cells
(data_dropped_NAN_CECs) + all labelled WBCs (0ADD705_gated_full_final.hdf5). Read-only on the source data.
Model code copied locally to bluev2_code/ (sha recorded).
"""
import sys, os, glob, json, hashlib, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE / 'bluev2_code'))
from models import build_simclr_model
from dataset import INPUT_MODE_5CH
OUT = REPO / 'analyses/bluev2_ctc_distance_20261123/reference'; OUT.mkdir(parents=True, exist_ok=True)
CKPT = os.environ.get('BLUEV2_ENCODER', 'raw/bluev2_encoder.pt')
RARE = os.environ.get('BLUEV2_REFERENCE_RARE', 'raw/bluev2_reference_rare')
WBC = os.environ.get('BLUEV2_REFERENCE_WBC', 'raw/bluev2_reference_wbc.hdf5')
ORDER = ['Large_Nuclear', 'IM_CTC', 'CTCs', 'PC_CTCs', 'CECs', 'Megakaryocytes', 'Large_Vimentin']  # class ids 0..6
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
assert sha(CKPT).startswith('7f058d269474e52f1d57')

imgs, msks, labs = [], [], []
for lab, t in enumerate(ORDER):
    for fp in sorted(glob.glob(f'{RARE}/{t}/*.hdf5')):
        with h5py.File(fp, 'r') as f:
            m = f['masks'][:]; m = m[..., None] if m.ndim == 3 else m
            imgs.append(f['images'][:]); msks.append(m); labs.append(np.full(len(m), lab))
with h5py.File(WBC, 'r') as f:
    wi = f['padded_images'][:]; wm = f['masks'][:]
wm = wm[..., None] if wm.ndim == 3 else wm
feat = pd.read_csv(OUT / 'wbc_multiclass5.csv')  # exported with repo venv (PyTables) from WBC 'features'
ok = wm.reshape(len(wm), -1).sum(1) > 0
wl = feat['Multiclass_5'].map({'Granulocytes': 8, 'T-cells': 7, 'B-cells': 7, 'NK-cells': 7, 'Monocyte/Macrophages': 9}).to_numpy()
ok &= ~pd.isna(wl)
imgs.append(wi[ok]); msks.append(wm[ok]); labs.append(wl[ok].astype(int))
X = np.concatenate(imgs).astype(np.float32); M = (np.concatenate(msks) > 0).astype(np.float32); y = np.concatenate(labs)
print('reference cells', X.shape, np.bincount(y), flush=True)

ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
cfg = ckpt.get('config', {}).get('model', {}); bkb = cfg.get('backbone', {})
model = build_simclr_model(backbone_name=bkb.get('name', 'resnet18'), in_channels=5, input_mode=cfg.get('input_mode', INPUT_MODE_5CH),
                           representation_dim=512, projection_dim=512, custom_target=bkb.get('custom_target'), custom_kwargs=bkb.get('custom_kwargs') or {})
model.load_state_dict(ckpt['model_state_dict'], strict=True); model.eval()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model.to(dev)
Z = []
with torch.no_grad():
    for s in range(0, len(X), 512):
        x = np.concatenate([X[s:s+512] * M[s:s+512] / 65535.0, M[s:s+512]], -1)
        Z.append(model.encode(torch.from_numpy(x).permute(0, 3, 1, 2).to(dev)).float().cpu().numpy())
Z = np.concatenate(Z)
np.save(OUT / 'reference_z512.npy', Z.astype(np.float32)); np.save(OUT / 'reference_labels.npy', y)

spec = importlib.util.spec_from_file_location('bluev2', REPO / 'runs/bluev2_ctc_comparison_20261110_v1b/package/Phenotyping.py')
ph = importlib.util.module_from_spec(spec); spec.loader.exec_module(ph)
mdl = ph.load_model(REPO / 'runs/bluev2_ctc_comparison_20261110_v1b/package/BLUEV2_LR_weights.npz')
p = ph.predict_probabilities(Z, mdl)
acc = {int(c): float((p.argmax(1)[y == c] == c).mean()) for c in np.unique(y)}
# compare with the published L2-normalised reference embeddings (same cell order)
old = np.load(os.environ.get('BLUEV2_REFERENCE_EMBEDDINGS', 'raw/bluev2_reference_embeddings.npy'))
cos = None
if len(old) == len(Z):
    zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); cos = float(np.median((zn * old).sum(1)))
rec = dict(n=int(len(y)), class_counts=np.bincount(y).tolist(), classifier_accuracy_by_class=acc,
           overall_accuracy=float((p.argmax(1) == y).mean()), median_cosine_vs_published_reference_embeddings=cos,
           scaler_mean_norm_check=float(np.linalg.norm(Z.mean(0) - mdl['scaler_mean'])), checkpoint=CKPT,
           code_sha256={f: sha(HERE / 'bluev2_code' / f) for f in ['models.py', 'dataset.py']})
json.dump(rec, open(OUT / 'reference_receipt.json', 'w'), indent=1); print(json.dumps(rec, indent=1))
