"""Matched gripper-control feasibility tests, not learned policy evaluation."""
from testbed import *
import sys,time
sys.path.insert(0,str(ROOT/'vendor/UT-Austin-RobIn-oopsieverse-a739f99'))
from damagesim.core.evaluators.mechanical import MechanicalDamageEvaluator

class Evaluator(MechanicalDamageEvaluator):
 def __init__(self,m,d,dt):
  self.m,self.d,self.dt=m,d,dt;self.bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'egg_main')
  super().__init__(None,damage_threshold=15,damage_scale=1,impact_damage_sensitivity=10,qs_damage_sensitivity=1)
 def _get_damageable_part_names(self):return ['egg_main']
 def _get_part_linear_velocity(self,p):return self.d.cvel[self.bid,3:6].copy()
 def _get_part_mass(self,p):return self.m.body_mass[self.bid]
 def _get_timestep(self):return self.dt
 def _get_part_contacts(self,p):
  out=[]
  for c in self.d.contact:
   if self.bid not in [self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]] or c.efc_address<0:continue
   force=abs(self.d.efc_force[c.efc_address])
   if force>1e-6:out.append({'force':force*c.frame[:3],'magnitude':float(force),'geom1':int(c.geom1),'geom2':int(c.geom2)})
  return out

def run(m,state,target,steps=40):
 d=mujoco.MjData(m);restore(m,d,state);base=d.qpos.copy();egg=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'egg_main');eef=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'gripper0_right_grip_site')
 ev=Evaluator(m,d,.005);alt=Evaluator(m,d,.05)
 for e in [ev,alt]:e.prev_linear_velocities['egg_main']=d.cvel[egg,3:6].copy()
 health,ah=100.,100.;trace=[]
 for step in range(steps):
  for sub in range(25):
   for a in range(11):
    j=m.actuator_trnid[a,0];q=m.jnt_qposadr[j];v=m.jnt_dofadr[j]
    if a<7:d.ctrl[a]=np.clip(500*(base[q]-d.qpos[q])-35*d.qvel[v]+d.qfrc_bias[v],*m.actuator_ctrlrange[a])
    elif a<10:d.ctrl[a]=np.clip(10*(base[q]-d.qpos[q]),*m.actuator_ctrlrange[a])
    else:d.ctrl[a]=np.clip(10000*(base[q]-d.qpos[q])-500*d.qvel[v]+d.qfrc_bias[v],*m.actuator_ctrlrange[a])
   goal=target
   if target=='slow':goal=max(0,float(base[m.jnt_qposadr[m.actuator_trnid[11,0]]])-.001*(step+1))
   d.ctrl[11]=float(goal);d.ctrl[12]=-float(goal);mujoco.mj_step(m,d)
  dmg=ev.generate_damage()['egg_main'];ad=alt.generate_damage()['egg_main'];health=max(0,health-dmg);ah=max(0,ah-ad)
  trace.append({'t':(step+1)*.05,'health':health,'health_dt0050':ah,'impact':ev.impact_forces['egg_main'][-1],'qs':ev.filtered_qs_forces['egg_main'][-1],'egg_pos':d.xpos[egg].tolist(),'eef_pos':d.site_xpos[eef].tolist(),'qpos':d.qpos[:20].tolist(),'target':float(goal),'contacts':len(ev.contacts_by_part['egg_main'][-1])})
 x=np.array([v['eef_pos'] for v in trace]);return {'loss':100-health,'loss_dt0050':100-ah,'peak_qs':max(v['qs'] for v in trace),'peak_impact':max(v['impact'] for v in trace),'eef_drift_m':float(np.max(np.linalg.norm(x-x[0],axis=1))),'jerk_p95':float(np.percentile(np.linalg.norm(np.diff(x,n=3,axis=0),axis=1)/.05**3,95)),'finite':bool(np.isfinite(d.qpos).all()),'trace':trace}

if __name__=='__main__':
 rows=[];skips=[];start=time.time()
 with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
  for n in range(0,60,5):
   name=f'demo_{n}';g=f['data/'+name];dist=np.linalg.norm(g['obs/robot0_eef_pos'][:]-g['obs/egg_pos'][:],axis=1);q=g['obs/robot0_gripper_qpos'][:];ap=q[:,0]-q[:,1];ids=np.flatnonzero((dist<.015)&(ap>.065))
   if not len(ids):skips.append(name);continue
   k=int(ids[0]);xml,_=build(g.attrs['model_file']);m=mujoco.MjModel.from_xml_string(xml)
   for label,target in [('open',.04),('gentle',.027),('close',0.),('slow_close','slow')]:
    result=run(m,g['states'][k],target);result.update(episode=name,start_frame=k,controller=label,recorded_start_health=float(g['obs/health'][k,0]));rows.append(result)
    print(name,label,'loss',round(result['loss'],2),'alt_loss',round(result['loss_dt0050'],2),'qs',round(result['peak_qs'],2),'drift',round(result['eef_drift_m'],4),flush=True)
 (ROOT/'results/simulator_branches.json').write_text(json.dumps({'scope':'Reduced scene, local gripper manipulation, fresh health=100; not original controller or policy replay','skipped':skips,'runtime_s':time.time()-start,'runs':rows},indent=2))
 print('done',len(rows),'seconds',time.time()-start)
