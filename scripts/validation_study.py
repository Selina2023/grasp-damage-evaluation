"""Prospectively frozen 12-start × 8-condition validation; see VALIDATION_PROTOCOL.md."""
from simulator_experiments import *
import argparse,hashlib
sys.path.insert(0,str(RS.parent))
from robosuite.utils.binding_utils import MjSim
from robosuite.robots import ROBOT_CLASS_MAPPING
from robosuite.controllers import load_composite_controller_config
from robosuite.models.grippers.panda_gripper import PandaGripper

def position_gripper(self,action):
 self.current_action=np.clip(np.array([-1.,1.])*action[0],-1.,1.);return self.current_action
PandaGripper.format_action=position_gripper
OUT=ROOT/'results/validation_study';OUT.mkdir(exist_ok=True)
meta={r['episode']:r for r in json.loads((ROOT/'results/episode_checks.json').read_text())}
conditions=[(f't{target:.3f}_r{rate:.3f}',target,rate) for target in [.024,.022,.020,.018] for rate in [.010,.040]]
rows=[];eligible={False:[],True:[]};start=time.time()
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name in sorted(f['data'],key=lambda n:int(n.split('_')[-1])):
  g=f['data/'+name];q=g['obs/robot0_gripper_qpos'][:];dist=np.linalg.norm(g['obs/robot0_eef_pos'][:]-g['obs/egg_pos'][:],axis=1);ids=np.flatnonzero((dist<.015)&(q[:,0]-q[:,1]>.065))
  if len(ids):eligible[meta[name]['feedback']].append((name,int(ids[0])))
 used={r[0] for r in json.loads((ROOT/'results/main_study/selection.json').read_text())['selected']}|{f'demo_{i}' for i in range(0,60,5)}
 selected=[]
 for fb in [False,True]:
  arr=[v for v in eligible[fb] if v[0] not in used];assert len(arr)>=6
  selected.extend([(arr[i][0],arr[i][1],fb) for i in np.linspace(0,len(arr)-1,6,dtype=int)])
 (OUT/'selection.json').write_text(json.dumps({'eligible':{str(k):v for k,v in eligible.items()},'selected':selected,'conditions':conditions,'protocol_sha256':hashlib.sha256((ROOT/'VALIDATION_PROTOCOL.md').read_bytes()).hexdigest()},indent=2))
 for name,k,fb in selected:
  g=f['data/'+name];xml,removed=build(g.attrs['model_file']);base=mujoco.MjModel.from_xml_string(xml)
  for label,target,rate in conditions:
   # A fresh MjData and controller per branch, same compiled immutable scene model.
   sim=MjSim(base);m=sim.model._model;d=sim.data._data
   robot=ROBOT_CLASS_MAPPING['PandaOmron']('PandaOmron',composite_controller_config=load_composite_controller_config(robot='PandaOmron'),control_freq=20)
   robot.load_model();robot.reset_sim(sim);robot.setup_references();robot.reset(deterministic=True);sim.set_state_from_flattened(g['states'][k]);sim.forward();robot.composite_controller.update_state()
   for c in robot.part_controllers.values():c.update(force=True);c.reset_goal()
   robot.part_controllers['right'].update_initial_joints(robot.part_controllers['right'].joint_pos.copy())
   ev=Evaluator(m,d,.005);alt=Evaluator(m,d,.05)
   for e in [ev,alt]:e.prev_linear_velocities['egg_main']=d.cvel[ev.bid,3:6].copy()
   eef=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'gripper0_right_grip_site');initial_egg=d.xpos[ev.bid].copy();initial_eef=d.site_xpos[eef].copy();qids=[m.jnt_qposadr[m.actuator_trnid[a,0]] for a in [11,12]]
   initial_finger=float(np.mean(abs(d.qpos[qids])));ramp_steps=0 if rate is None else int(np.ceil(max(0,initial_finger-target)/rate/.05));health=ah=100.;trace=[]
   for step in range(ramp_steps+60):
    phase='ramp' if step<ramp_steps else ('hold' if step<ramp_steps+20 else 'lift')
    goal=target if rate is None else max(target,initial_finger-rate*.05*(step+1))
    a=np.zeros(12);a[11]=-1;a[10]=1-2*goal/.04
    if phase=='lift':a[2]=np.clip((initial_eef[2]+.08-d.site_xpos[eef,2])/.05,0,.2)
    for sub in range(25):sim.step1();robot.control(a,policy_step=sub==0);sim.step2()
    damage=float(ev.generate_damage()['egg_main']);ad=float(alt.generate_damage()['egg_main']);before=health;health=max(0,health-damage);ah=max(0,ah-ad)
    trace.append(dict(time=(step+1)*.05,phase=phase,health=health,alt_health=ah,loss_increment=before-health,damage_potential_increment=damage,egg_pos=d.xpos[ev.bid].tolist(),eef_pos=d.site_xpos[eef].tolist(),aperture=float(d.qpos[qids[0]]-d.qpos[qids[1]]),finger_target=goal,qs=ev.filtered_qs_forces['egg_main'][-1],impact=ev.impact_forces['egg_main'][-1],contacts=ev.contacts_by_part['egg_main'][-1]))
   rise=np.array([v['egg_pos'][2]-initial_egg[2] for v in trace]);row=dict(episode=name,feedback=fb,start_frame=k,condition=label,target=target,rate=rate,ramp_steps=ramp_steps,recorded_start_health=float(g['obs/health'][k,0]),initial_egg=initial_egg.tolist(),initial_eef=initial_eef.tolist(),initial_aperture=float(g['obs/robot0_gripper_qpos'][k,0]-g['obs/robot0_gripper_qpos'][k,1]),loss=100-health,alt_loss=100-ah,phase_loss={p:sum(v['loss_increment'] for v in trace if v['phase']==p) for p in ['ramp','hold','lift']},benchmark_height_success=bool(trace[-1]['egg_pos'][2]>=.97),lift_success=bool(min(rise[-5:])>=.05),drop_proxy=bool(np.any(rise>=.05) and min(rise[-5:])<.05),finite=bool(np.isfinite(d.qpos).all()),trace=trace)
   # Contact vectors are numpy arrays in the upstream evaluator.
   (OUT/f'{name}_{label}.json').write_text(json.dumps(row,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)))
   rows.append({k:v for k,v in row.items() if k!='trace'});print(len(rows),name,label,'loss',round(row['loss'],3),'lift',row['lift_success'],flush=True)
 (OUT/'controlled_summary.json').write_text(json.dumps({'runtime_s':time.time()-start,'runs':rows},indent=2))
print('COMPLETE',len(rows),flush=True)
