"""Task illustrations from recorded simulator states; visual changes only."""
import sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from testbed import *
import imageio.v3 as iio
OUT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 g=f['data/demo_0'];xml,_=build(g.attrs['model_file']);m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
 opt=mujoco.MjvOption();opt.geomgroup[0]=0;opt.sitegroup[:]=0
 # Rendering-only coloring: no contact or physical parameter is modified.
 for i in range(m.ngeom):
  n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or ''
  if m.geom_rgba[i,3]>0:
   m.geom_matid[i]=-1
   m.geom_rgba[i,:3]=[.72,.75,.78]
   if n.startswith(('robot0','gripper0')):m.geom_rgba[i,:3]=[.30,.38,.46]
  if n=='egg_g0':m.geom_rgba[i]=[.96,.66,.24,1]
 m.light_diffuse[:]*=.35;m.light_ambient[:]*=.35;m.light_specular[:]*=.15
 m.vis.headlight.diffuse[:]=[.55,.55,.55];m.vis.headlight.ambient[:]=[.3,.3,.3];m.vis.headlight.specular[:]=[.05,.05,.05]
 cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=g['obs/egg_pos'][135];cam.lookat[2]+=.025;cam.distance=.36;cam.elevation=-18
 metadata={'episode':'demo_0','source':'Recorded qpos/qvel re-rendered in reduced scene; stored health annotation, not simulated fracture.','visual_changes':'Egg recolored gold and robot blue-gray for contrast, fixed camera and lighting only; scene dynamics unchanged.','frames':[]}
 m.vis.global_.offwidth=1280; m.vis.global_.offheight=960
 with mujoco.Renderer(m,height=960,width=1280) as renderer:
  restore(m,d,g['states'][135]);fig,axs=plt.subplots(2,2,figsize=(10,7))
  for ax,az in zip(axs.flat,[0,90,180,270]):
   cam.azimuth=az;renderer.update_scene(d,camera=cam,scene_option=opt);im=renderer.render();iio.imwrite(OUT/f'camera_{az}.png',im);ax.imshow(im);ax.axis('off');ax.set_title(f'azimuth {az}')
  fig.tight_layout();fig.savefig(OUT/'camera_choices.png',dpi=140);plt.close(fig)
  # Default candidate, adjust view after inspecting camera choices.
  cam.azimuth=270
  for stage,k in [('approach',75),('grasp',155),('lift',181)]:
   restore(m,d,g['states'][k]);renderer.update_scene(d,camera=cam,scene_option=opt);iio.imwrite(OUT/f'task_{stage}.png',renderer.render());metadata['frames'].append({'stage':stage,'frame':k,'time_s':k*.05,'health':float(g['obs/health'][k,0]),'egg_xyz':g['obs/egg_pos'][k].tolist(),'eef_xyz':g['obs/robot0_eef_pos'][k].tolist()})
 (OUT/'task_image_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
