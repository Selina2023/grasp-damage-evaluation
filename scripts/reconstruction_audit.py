from simulator_experiments import *
from collections import Counter
rows=[];count=Counter();start=time.time()
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for n in range(0,60,5):
  name=f'demo_{n}';g=f['data/'+name];xml,removed=build(g.attrs['model_file']);m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);ev=Evaluator(m,d,.005)
  errors=[];imp=[];qs=[];oldim=[];oldqs=[]
  for k,state in enumerate(g['states'][:]):
   restore(m,d,state);ev.generate_damage();errors.append(float(np.linalg.norm(d.xpos[ev.bid]-g['obs/egg_pos'][k])));imp.append(ev.impact_forces['egg_main'][-1]);qs.append(ev.filtered_qs_forces['egg_main'][-1]);v=json.loads(g['info/damage_info'][k])['egg']['egg_main']['mechanical'];oldim.append(v['impact_forces']);oldqs.append(v['filtered_qs_forces'])
  rows.append(dict(episode=name,frames=len(errors),egg_position_max_error_m=max(errors),impact_mean_abs_error=float(np.mean(abs(np.array(imp[1:])-oldim[1:]))),qs_mean_abs_error=float(np.mean(abs(np.array(qs)-oldqs))),qs_max_abs_error=float(np.max(abs(np.array(qs)-oldqs))),logged_peak_qs=max(oldqs),restored_peak_qs=max(qs)))
  print(rows[-1],flush=True)
(ROOT/'results/reconstruction_audit.json').write_text(json.dumps({'runtime_s':time.time()-start,'episodes':rows},indent=2))
