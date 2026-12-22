"""Pooled, macro and per-cancer-type test AUROC of SPECTRA with 95% CIs (shared-control stratified bootstrap, B=4000,
audited reporting types), for Figure 2. Aggregate output only."""
import pandas as pd
from pkg_common import OUT, Boot, cohort
d = cohort(); bt = Boot(d); r = bt.ci(d.probability.to_numpy())
n = d[d.label == 1].type.value_counts()
pd.DataFrame([dict(metric=k, auroc=v[0], lo=v[1], hi=v[2], cases=int(n.get(k, 713 if k in ('pooled', 'macro') else 0)), controls=44) for k, v in r.items()]).to_csv(OUT / 'spectra_auroc_ci.csv', index=False)
print(pd.read_csv(OUT / 'spectra_auroc_ci.csv').round(3).to_string(index=False))
