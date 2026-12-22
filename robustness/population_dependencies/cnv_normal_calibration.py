"""False-altered rate of the copy-number caller (validation/single_cell_cnv/caller.py) on known-normal cells:
sequenced cells from normal blood donors and picked leukocytes. exclude the 10 normal-donor cells
from slide 0A69E06 (one acquisition batch, each 38-51% of the genome altered; consistent with spike-in cancer cells, not normal
cells). Aggregate output only."""
import json
import pandas as pd
from pkg_common import OUT, REPO

EXCLUDE_SLIDES = ['0A69E06']
C = pd.read_csv(REPO / 'analyses/cnv_attribution_20261112/cnv_calls_all_cells_private.csv', dtype={'slide_id': str})
nbd = C.cancer_type.eq('NormalBloodDonor'); wbc = C.wbc.eq(True)
excl = nbd & C.slide_id.isin(EXCLUDE_SLIDES); assert excl.sum() == 10
keep = (nbd | wbc) & ~excl
res = dict(known_normal_cells=int(keep.sum()), normal_donor_cells=int((nbd & ~excl).sum()), picked_leukocytes=int(wbc.sum()),
           altered=int(C[keep].altered.sum()), false_altered_rate=float(C[keep].altered.mean()),
           excluded=dict(slides=EXCLUDE_SLIDES, cells=int(excl.sum()), reason='one batch, all heavily altered; consistent with spike-in cells'))
json.dump(res, open(OUT / 'cnv_normal_calibration.json', 'w'), indent=1); print(res)
