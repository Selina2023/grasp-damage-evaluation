"""Reduced-scene MuJoCo testbed: preserves recorded joint layout and egg geometry.
Removes unavailable mesh geoms and textures; logs every removal. Not full benchmark replay.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import json,os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'results/mpl'))
import h5py,numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[1]
RS=ROOT/'vendor/ARISE-Initiative-robosuite-aaa8b9b/robosuite'
RC=ROOT/'vendor/robocasa-robocasa-97a4060/robocasa'

def build(xml):
 r=ET.fromstring(xml);asset=r.find('asset');missing=[];removed=[]
 for e in list(asset):
  if e.tag=='texture':asset.remove(e);continue
  if e.tag=='material':e.attrib.pop('texture',None)
  p=e.get('file')
  if p:
   for n,base in [('robosuite',RS),('robocasa',RC)]:
    if '/'+n+'/models/' in p:
     q=base/'models'/p.split('/'+n+'/models/')[-1];e.set('file',str(q));break
   if not Path(e.get('file')).exists():missing.append(e.get('name'));removed.append({'asset':e.get('name'),'file':e.get('file')});asset.remove(e)
 for parent in r.iter():
  for e in list(parent):
   if e.tag=='geom' and e.get('mesh') in missing:
    removed.append({'geom':e.get('name'),'mesh':e.get('mesh'),'collision':not(e.get('contype')=='0' and e.get('conaffinity')=='0'),'parent':parent.get('name')});parent.remove(e)
 # No joint/body deletion; keeping original ordering is essential to restoring qpos/qvel.
 return ET.tostring(r,encoding='unicode'),removed

def restore(m,d,state):
 assert len(state)==1+m.nq+m.nv+m.na,(len(state),m.nq,m.nv,m.na)
 mujoco.mj_resetData(m,d);d.time=state[0];d.qpos[:]=state[1:1+m.nq];d.qvel[:]=state[1+m.nq:1+m.nq+m.nv]
 if m.na:d.act[:]=state[1+m.nq+m.nv:]
 mujoco.mj_forward(m,d)

if __name__=='__main__':
 with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
  g=f['data/demo_0'];xml,removed=build(g.attrs['model_file']);(ROOT/'results/reduced_scene.xml').write_text(xml);(ROOT/'results/removed_assets.json').write_text(json.dumps(removed,indent=2))
  m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);restore(m,d,g['states'][100]);egg=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'egg_main')
  print('model',m.nq,m.nv,m.nu,'timestep',m.opt.timestep,'egg',egg,'egg mass',m.body_mass[egg]);print('egg recorded',g['obs/egg_pos'][100],'restored',d.xpos[egg]);print('actuators',[(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_ACTUATOR,i),m.actuator_trnid[i].tolist(),m.actuator_ctrlrange[i].tolist()) for i in range(m.nu)])
  print('removed',len(removed),'collision',sum(v.get('collision',False) for v in removed));print('contacts',d.ncon)
  for _ in range(25):mujoco.mj_step(m,d)
  print('step completed',d.time,'finite',bool(np.isfinite(d.qpos).all()))
  try:
   import imageio.v3 as iio
   with mujoco.Renderer(m,height=480,width=640) as renderer:
    restore(m,d,g['states'][100]);renderer.update_scene(d,camera='robot0_agentview_right');iio.imwrite(ROOT/'results/testbed_scene.png',renderer.render())
   print('rendered')
  except Exception as e: print('render failed',repr(e))
