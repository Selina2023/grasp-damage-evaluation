"""Reduced-scene hybrid restore/step replay with upstream RoboSuite controller."""
from simulator_experiments import *
sys.path.insert(0,str(RS.parent))
from robosuite.utils.binding_utils import MjSim
from robosuite.robots import ROBOT_CLASS_MAPPING
from robosuite.controllers import load_composite_controller_config
# Equivalent to upstream io_utils.patch_gripper_for_position_control, without UI imports.
from robosuite.models.grippers.panda_gripper import PandaGripper
def position_gripper(self,action):
 self.current_action=np.clip(np.array([-1.,1.])*action[0],-1.,1.)
 return self.current_action
PandaGripper.format_action=position_gripper
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--all',action='store_true');parser.add_argument('--free',action='store_true');args=parser.parse_args()
rows=[]
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name in ([f'demo_{n}' for n in range(60)] if args.all else ['demo_0','demo_10','demo_20','demo_30','demo_40','demo_50']):
  g=f['data/'+name];xml,_=build(g.attrs['model_file']);sim=MjSim.from_xml_string(xml);m=sim.model._model;d=sim.data._data
  robot=ROBOT_CLASS_MAPPING['PandaOmron']('PandaOmron',composite_controller_config=load_composite_controller_config(robot='PandaOmron'),control_freq=20)
  robot.load_model();robot.reset_sim(sim);robot.setup_references();robot.reset(deterministic=True)
  states=g['states'][:];actions=g['actions'][:];sim.set_state_from_flattened(states[0]);sim.forward();robot.composite_controller.update_state()
  if args.free:
   for c in robot.part_controllers.values():c.update(force=True);c.reset_goal()
  ev=Evaluator(m,d,.005);health=100.;err=[];forces=[]
  for i in range(len(states)-1):
   if not args.free:
    sim.set_state_from_flattened(states[i]);sim.forward();ev.prev_linear_velocities['egg_main']=d.cvel[ev.bid,3:6].copy()
   elif i==0:ev.prev_linear_velocities['egg_main']=d.cvel[ev.bid,3:6].copy()
   # Dataset: arm[0:6], gripper[6], base[7:10], torso[10], mode[11].
   # Pinned controller: arm[0:6], torso[6], base[7:10], gripper[10], mode[11].
   a=actions[i+1].copy();a[6],a[10]=actions[i+1,10],actions[i+1,6]
   for sub in range(25):
    sim.step1();robot.control(a,policy_step=sub==0);sim.step2()
   health=max(0,health-ev.generate_damage()['egg_main']);err.append(float(np.linalg.norm(d.xpos[ev.bid]-g['obs/egg_pos'][i+1])));forces.append(ev.filtered_qs_forces['egg_main'][-1])
  row=dict(episode=name,observed_loss=float(100-g['obs/health'][-1,0]),replayed_loss=100-health,egg_position_mean_error_m=float(np.mean(err)),egg_position_max_error_m=max(err),peak_qs=max(forces));rows.append(row);print(row,flush=True)
(ROOT/('results/action_replay_free.json' if args.free else ('results/action_replay_all.json' if args.all else 'results/action_replay.json'))).write_text(json.dumps(rows,indent=2))
