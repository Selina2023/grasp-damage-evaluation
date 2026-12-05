"""Reconstruct the published height predicate from saved scene XML and egg poses.
This is a reconstructed predicate, not a logged task-success field.
"""
from pathlib import Path
import xml.etree.ElementTree as E,json
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];rows=[]
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name,g in f['data'].items():
  root=E.fromstring(g.attrs['model_file']);body=root.find('.//body[@name="island_island_group_main"]');reg=body.find('geom[@name="island_island_group_reg_main"]');surface=float(body.get('pos').split()[2])+float(reg.get('size').split()[2]);z=g['obs/egg_pos'][:,2];loss=float(g['obs/health'][0,0]-g['obs/health'][-1,0]);rows.append(dict(episode=name,surface_z=surface,final_success_height_predicate=bool(z[-1]-surface>=.05),ever_success_height_predicate=bool(np.any(z-surface>=.05)),loss=loss))
(ROOT/'results/reconstructed_success.json').write_text(json.dumps(rows,indent=2))
print('n',len(rows),'final success',sum(r['final_success_height_predicate'] for r in rows),'ever',sum(r['ever_success_height_predicate'] for r in rows),'final_success_damaged',sum(r['final_success_height_predicate'] and r['loss']>=1 for r in rows),'safe_final_success',sum(r['final_success_height_predicate'] and r['loss']<1 for r in rows),'surface range',min(r['surface_z'] for r in rows),max(r['surface_z'] for r in rows))
