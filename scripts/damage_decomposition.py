"""Rescore logged force components; this is label sensitivity, not a new simulation."""
from pathlib import Path
import h5py,numpy as np,json
ROOT=Path(__file__).resolve().parents[1];rows=[]
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name,g in f['data'].items():
  v=[json.loads(x)['egg']['egg_main']['mechanical'] for x in g['info/damage_info'][:]]
  im=np.array([x['impact_forces'] for x in v]);qs=np.array([x['filtered_qs_forces'] for x in v]);dm=np.array([x['damage'] for x in v]);active=dm>0
  rows.append(dict(episode=name,observed_loss=float(g['obs/health'][0,0]-g['obs/health'][-1,0]),alternative_rescored_loss=float(min(100,np.clip(im[1:]+qs[1:]-15,0,100).sum())),qs_only_rescored_loss=float(min(100,np.clip(qs[1:]-15,0,100).sum())),impact_only_rescored_loss=float(min(100,np.clip(10*im[1:]-15,0,100).sum())),damage_frames=int(active.sum()),qs_dominant_frames=int(np.sum(active&(qs>10*im))),impact_dominant_frames=int(np.sum(active&(10*im>qs)))))
(ROOT/'results/damage_decomposition.json').write_text(json.dumps(rows,indent=2))
for k in ['observed_loss','alternative_rescored_loss','qs_only_rescored_loss','impact_only_rescored_loss']:print(k,sum(r[k]>=1 for r in rows),np.mean([r[k] for r in rows]))
