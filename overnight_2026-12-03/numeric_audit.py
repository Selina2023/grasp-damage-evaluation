"""Check finite models and BLAS warning outputs against explicit scalar contractions."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,joblib
from scipy.special import expit
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent
features=json.loads((P/'features.json').read_text());protocol=json.loads((P/'protocol.json').read_text());models=joblib.load(P/'trained_models.joblib');train=[r for r in features if r['phase']=='ramp_hold'and r['cohort']=='train'];test=[r for r in features if r['phase']=='ramp_hold'and r['cohort']=='test'];y=np.array([r['phase_loss']for r in train]);yb=(y>=1).astype(float);out={}
with threadpool_limits(limits=1):
 for group,keys in protocol['feature_groups'].items():
  X=np.array([[r[k]for k in keys]for r in train]);V=np.array([[r[k]for k in keys]for r in test]);result={}
  for task in ['severity','classification']:
   pipe=models[group]['linear_'+task];scaler=pipe[0];model=pipe[1];Z=(X-scaler.mean_)/scaler.scale_;T=(V-scaler.mean_)/scaler.scale_;coef=np.asarray(model.coef_).reshape(-1);inter=float(np.asarray(model.intercept_).reshape(-1)[0]);assert np.isfinite(coef).all()and np.isfinite(inter)
   linear=np.einsum('ni,i->n',T,coef)+inter
   with np.errstate(all='ignore'):
    actual=pipe.predict(V)if task=='severity'else pipe.predict_proba(V)[:,1]
   expected=linear if task=='severity'else expit(linear);assert np.isfinite(actual).all();delta=float(max(abs(actual-expected)));assert delta<1e-9
   result[task]={'finite':True,'prediction_vs_explicit_contraction_max_error':delta,'max_abs_coefficient':float(max(abs(coef)))}
   if task=='severity':
    A=np.c_[np.ones(len(Z)),Z];reg=np.eye(A.shape[1]);reg[0,0]=0;ref=np.linalg.lstsq(np.r_[A,reg],np.r_[y,np.zeros(A.shape[1])],rcond=None)[0];coefficient_error=float(max(abs(np.r_[inter,coef]-ref)));assert coefficient_error<1e-7;result[task]['coefficient_vs_augmented_lstsq_max_error']=coefficient_error
   else:
    pp=expit(np.einsum('ni,i->n',Z,coef)+inter);gradient=np.r_[np.mean(pp-yb),(np.einsum('ni,n->i',Z,pp-yb)+coef)/len(y)];result[task]['scaled_objective_gradient_max_abs']=float(max(abs(gradient)));result[task]['n_iterations']=int(model.n_iter_[0])
  out[group]=result
(P/'numeric_audit.json').write_text(json.dumps({'scope':'Reported NumPy/BLAS warning audit; verifies actual arrays without suppressing invalid values. No model changes.','groups':out},indent=2)+'\n');print(json.dumps(out,indent=2))
