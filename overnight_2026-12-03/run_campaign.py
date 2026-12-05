"""Matched-geometry/controller-response campaign. New protocol, original data read-only."""
import sys,os,time,json,hashlib,datetime,argparse,traceback,signal
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'scripts'))
from simulator_experiments import *
sys.path.insert(0,str(RS.parent))
from robosuite.utils.binding_utils import MjSim
from robosuite.robots import ROBOT_CLASS_MAPPING
from robosuite.controllers import load_composite_controller_config
from robosuite.models.grippers.panda_gripper import PandaGripper

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x),allow_nan=False));temp.replace(path)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def position_gripper(self,action):
 self.current_action=np.clip(np.array([-1.,1.])*action[0],-1.,1.);return self.current_action
PandaGripper.format_action=position_gripper

def make_manifest():
 protocol=json.loads((HERE/'protocol.json').read_text());old=json.loads((ROOT/'results/main_study/selection.json').read_text());val=json.loads((ROOT/'results/validation_study/selection.json').read_text());used={r[0] for r in old['selected']+val['selected']}|{f'demo_{i}' for i in range(0,60,5)}
 train=[{'episode':n,'frame':k,'feedback':bool(f),'cohort':'train'} for n,k,f in old['selected']]
 test=[{'episode':n,'frame':k,'feedback':fb=='True','cohort':'test'} for fb,rows in old['eligible'].items() for n,k in rows if n not in used]
 assert len(train)==24 and len(test)==16
 rows=[]
 for start in train+test:
  for target,rate in protocol['commands']:
   for oi,(ox,oy) in enumerate(protocol['offsets_world_m']):
    rows.append(dict(start,target=target,rate=rate,offset_x=ox,offset_y=oy,offset_id=oi,gain=1.,campaign='primary',run_id=f"{start['episode']}_t{target:.3f}_r{rate:.3f}_o{oi}_g1"))
 for start in test:
  for target,rate in protocol['commands']:
   for gain in protocol['secondary_gains']:
    rows.append(dict(start,target=target,rate=rate,offset_x=0.,offset_y=0.,offset_id=0,gain=gain,campaign='gain_shift',run_id=f"{start['episode']}_t{target:.3f}_r{rate:.3f}_o0_g{gain:g}"))
 return {'created_utc':utc(),'protocol_sha256':digest(HERE/'protocol.json'),'training_starts':train,'test_starts':test,'runs':rows}

def contact_info(m,d,egg,finger_bodies):
 out=[];loads=[0.,0.];maxdepth=0.
 for c in d.contact:
  b1=int(m.geom_bodyid[c.geom1]);b2=int(m.geom_bodyid[c.geom2])
  if egg not in [b1,b2]:continue
  force=float(abs(d.efc_force[c.efc_address])) if c.efc_address>=0 else 0.
  other=b2 if b1==egg else b1;maxdepth=max(maxdepth,-float(c.dist))
  fi=next((i for i,bs in enumerate(finger_bodies) if other in bs),None)
  if fi is not None:loads[fi]+=force
  out.append({'geom1':int(c.geom1),'geom2':int(c.geom2),'normal_force':force,'finger':fi,'position':c.pos.copy().tolist(),'normal':c.frame[:3].copy().tolist(),'distance':float(c.dist)})
 return {'contacts':out,'finger_normal_loads':loads,'max_penetration_m':maxdepth}

def execute(g,item,output_dir):
 t0=time.perf_counter();xml,removed=build(g.attrs['model_file']);base=mujoco.MjModel.from_xml_string(xml);sim=MjSim(base);m=sim.model._model;d=sim.data._data
 gains_before=m.actuator_gainprm[[11,12]].copy();bias_before=m.actuator_biasprm[[11,12]].copy();factor=item['gain'];m.actuator_gainprm[[11,12],0]*=factor;m.actuator_biasprm[[11,12],1]*=factor
 assert np.allclose(m.actuator_gainprm[[11,12],0],-m.actuator_biasprm[[11,12],1])
 robot=ROBOT_CLASS_MAPPING['PandaOmron']('PandaOmron',composite_controller_config=load_composite_controller_config(robot='PandaOmron'),control_freq=20)
 robot.load_model();robot.reset_sim(sim);robot.setup_references();robot.reset(deterministic=True);sim.set_state_from_flattened(g['states'][item['frame']]);sim.forward()
 egg=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'egg_main');eef=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'gripper0_right_grip_site');egg_joint=int(m.body_jntadr[egg]);eggq=int(m.jnt_qposadr[egg_joint]);qids=[int(m.jnt_qposadr[m.actuator_trnid[a,0]]) for a in [11,12]]
 fb=[]
 for a in [11,12]:
  root=int(m.jnt_bodyid[m.actuator_trnid[a,0]]);bodies=set()
  for b in range(m.nbody):
   anc=b
   while anc>0:
    if anc==root:bodies.add(b);break
    anc=int(m.body_parentid[anc])
  fb.append(bodies)
 def refresh():
  robot.composite_controller.update_state()
  for c in robot.part_controllers.values():c.update(force=True);c.reset_goal()
  robot.part_controllers['right'].update_initial_joints(robot.part_controllers['right'].joint_pos.copy())
 def state():return np.r_[d.time,d.qpos.copy(),d.qvel.copy(),d.act.copy()]
 def snapshot(label,health=None):
  states[label]=state();metadata[label]={'simulation_time':float(d.time),'egg_pos':d.xpos[egg].copy().tolist(),'eef_pos':d.site_xpos[eef].copy().tolist(),'egg_quaternion_wxyz':d.qpos[eggq+3:eggq+7].copy().tolist(),'health':health,'camera':'robot0_agentview_right','contacts':contact_info(m,d,egg,fb)}
 states={};metadata={};snapshot('restored_approach');recorded_egg=d.xpos[egg].copy();d.qpos[eggq:eggq+2]+=[item['offset_x'],item['offset_y']];sim.forward();refresh();snapshot('pre_settle');settle=[]
 for step in range(10):
  a=np.zeros(12);a[11]=-1;a[10]=-1
  for sub in range(25):sim.step1();robot.control(a,policy_step=sub==0);sim.step2()
  settle.append({'time':(step+1)*.05,'egg_pos':d.xpos[egg].copy().tolist(),'eef_pos':d.site_xpos[eef].copy().tolist(),'aperture':float(d.qpos[qids[0]]-d.qpos[qids[1]]),**contact_info(m,d,egg,fb)})
 refresh();snapshot('post_settle',100.)
 ev=Evaluator(m,d,.005);alt=Evaluator(m,d,.05)
 for e in [ev,alt]:e.prev_linear_velocities['egg_main']=d.cvel[egg,3:6].copy()
 initial_egg=d.xpos[egg].copy();initial_eef=d.site_xpos[eef].copy();initial_finger=float(np.mean(abs(d.qpos[qids])));ramp_steps=int(np.ceil(max(0,initial_finger-item['target'])/item['rate']/.05));health=ah=100.;trace=[]
 for step in range(ramp_steps+60):
  phase='ramp' if step<ramp_steps else ('hold' if step<ramp_steps+20 else 'lift');goal=max(item['target'],initial_finger-item['rate']*.05*(step+1));a=np.zeros(12);a[11]=-1;a[10]=1-2*goal/.04
  if phase=='lift':a[2]=np.clip((initial_eef[2]+.08-d.site_xpos[eef,2])/.05,0,.2)
  peaks=np.zeros(2);depth=0.
  for sub in range(25):
   sim.step1();robot.control(a,policy_step=sub==0);sim.step2();ci=contact_info(m,d,egg,fb);peaks=np.maximum(peaks,ci['finger_normal_loads']);depth=max(depth,ci['max_penetration_m'])
  damage=float(ev.generate_damage()['egg_main']);ad=float(alt.generate_damage()['egg_main']);before=health;health=max(0,health-damage);ah=max(0,ah-ad)
  trace.append({'time':(step+1)*.05,'phase':phase,'health':health,'alt_health':ah,'loss_increment':before-health,'damage_potential_increment':damage,'egg_pos':d.xpos[egg].copy().tolist(),'eef_pos':d.site_xpos[eef].copy().tolist(),'aperture':float(d.qpos[qids[0]]-d.qpos[qids[1]]),'finger_target':goal,'qs':float(ev.filtered_qs_forces['egg_main'][-1]),'impact':float(ev.impact_forces['egg_main'][-1]),'finger_normal_load_substep_max':peaks.tolist(),'max_penetration_substep_m':depth,**ci})
  if step==ramp_steps-1:snapshot('closure_end',health)
  if step==ramp_steps+19:snapshot('hold_end',health)
 snapshot('lift_end',health)
 rise=np.array([v['egg_pos'][2]-initial_egg[2] for v in trace]);row=dict(item,ramp_steps=ramp_steps,recorded_start_health=float(g['obs/health'][item['frame'],0]),recorded_egg=recorded_egg.tolist(),initial_egg=initial_egg.tolist(),initial_eef=initial_eef.tolist(),initial_relative_egg_eef=(initial_egg-initial_eef).tolist(),initial_aperture=2*initial_finger,loss=100-health,alt_loss=100-ah,phase_loss={p:sum(v['loss_increment'] for v in trace if v['phase']==p) for p in ['ramp','hold','lift']},benchmark_height_success=bool(trace[-1]['egg_pos'][2]>=.97),lift_success=bool(min(rise[-5:])>=.05),drop_proxy=bool(np.any(rise>=.05) and min(rise[-5:])<.05),finite=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),settle_trace=settle,snapshots=metadata,gain_before=gains_before[:,0].tolist(),gain_after=m.actuator_gainprm[[11,12],0].tolist(),bias_before=bias_before[:,1].tolist(),bias_after=m.actuator_biasprm[[11,12],1].tolist(),trace=trace,created_utc=utc(),runtime_s=time.perf_counter()-t0)
 assert row['finite'];assert abs(sum(v['loss_increment'] for v in trace)-row['loss'])<1e-8
 np.savez_compressed(output_dir/(item['run_id']+'_states.npz'),**states)
 atomic(output_dir/(item['run_id']+'.json'),row)
 return row

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--max-runs',type=int);args=ap.parse_args();manifest_path=HERE/'manifest.json'
 if not manifest_path.exists():atomic(manifest_path,make_manifest())
 manifest=json.loads(manifest_path.read_text());assert manifest['protocol_sha256']==digest(HERE/'protocol.json');manifest_hash=digest(manifest_path)
 out=HERE/('pilot' if args.pilot else 'runs');out.mkdir(exist_ok=True)
 if args.pilot:
  planned=[dict(r,campaign='pilot') for r in manifest['runs'] if r['episode'] in ['demo_0','demo_30'] and r['target']==.018 and r['rate']==.04 and r['campaign']=='primary']
  planned +=[dict(r,run_id=r['run_id']+'_repeat') for r in planned if r['offset_id']==0]
  # Gain implementation checked only on already-used training starts.
  planned +=[dict(r,gain=g,run_id=r['run_id']+f'_gain{g:g}') for r in planned[:10] if r['offset_id']==0 for g in [.5,2.]]
 else:planned=manifest['runs']
 if args.max_runs:planned=planned[:args.max_runs]
 deadline=datetime.datetime.fromisoformat(json.loads((HERE/'protocol.json').read_text())['hard_deadline_utc'].replace('Z','+00:00'));done=[];failures=[];started=utc();t0=time.time()
 with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
  for item in planned:
   if datetime.datetime.now(datetime.timezone.utc)>=deadline:break
   result=out/(item['run_id']+'.json')
   stage=('pilot_' if args.pilot else '')+item['campaign']+'_'+item['cohort']
   atomic(HERE/('pilot_progress.json' if args.pilot else 'progress.json'),{'pid':os.getpid(),'started_utc':started,'updated_utc':utc(),'stage':stage,'current_run':item['run_id'],'completed':len(done),'planned':len(planned),'failures':len(failures),'manifest_sha256':manifest_hash})
   if result.exists():row=json.loads(result.read_text())
   else:
    try:row=execute(f['data/'+item['episode']],item,out)
    except Exception as ex:
     failure={'item':item,'error':repr(ex),'traceback':traceback.format_exc(),'timestamp':utc()};atomic(out/(item['run_id']+'_failure.json'),failure);failures.append(failure);print('FAIL',item['run_id'],repr(ex),flush=True);continue
   done.append({k:v for k,v in row.items() if k not in ['trace','settle_trace','snapshots']})
   print(len(done),'/',len(planned),stage,item['run_id'],'runtime_s',round(row['runtime_s'],2),flush=True)
  summary={'started_utc':started,'updated_utc':utc(),'runtime_s':time.time()-t0,'completed':len(done),'planned':len(planned),'failures':failures,'manifest_sha256':manifest_hash,'runs':done}
  atomic(HERE/('pilot_summary.json' if args.pilot else 'summary.json'),summary)
  atomic(HERE/('pilot_progress.json' if args.pilot else 'progress.json'),{k:v for k,v in summary.items() if k not in ['runs','failures']}|{'pid':os.getpid(),'stage':'complete' if len(done)==len(planned) else 'stopped','failure_count':len(failures)})
 print('FINISHED',len(done),'failures',len(failures),'seconds',time.time()-t0,flush=True)
if __name__=='__main__':main()
