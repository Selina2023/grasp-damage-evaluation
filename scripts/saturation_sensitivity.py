from phase_analysis import *
rows=json.loads((OUT/'phase_features.json').read_text());out={}
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for r in rows:r['start_health']=float(f['data/'+r['episode']+'/obs/health'][r['start'],0])
 for phase in ['grasp','lift']:
  rr=[r for r in rows if r['phase']==phase and r['variant']=='native'];out[phase]={}
  for cohort in ['positive_start_health','start_loss_below1']:
   ss=[r for r in rr if r['start_health']>(0 if cohort=='positive_start_health' else 99)]
   out[phase][cohort]={'n':len(ss),'new_damage_ge1':sum(r['phase_loss']>=1 for r in ss),'correlations':{k:correlation(ss,k) for k in CORE+EXT},'cv':[cv(ss,s,extra_covariates=['start_health'] if cohort=='positive_start_health' else None) for s in range(2832026,2832031)]}
(OUT/'saturation_sensitivity.json').write_text(json.dumps(out,indent=2));print(json.dumps({p:{c:{'n':v['n'],'damaged':v['new_damage_ge1'],'rho':{k:z['rho'] for k,z in v['correlations'].items()},'cv':v['cv'][0]} for c,v in vv.items()} for p,vv in out.items()},indent=2))
