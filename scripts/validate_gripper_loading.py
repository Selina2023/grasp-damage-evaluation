"""Independent accounting and regression check for the exploratory loading analysis."""
import json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'results/gripper_loading'
r=json.loads((P/'features.json').read_text());pred=json.loads((P/'predictions.json').read_text());assert len(r)==504
rr=[x for x in r if x['phase']=='ramp_hold'];assert len(rr)==168
for ph in ['hold','lift']:assert len([x for x in r if x['phase']==ph])==168
for scope,v in pred.items():
 for key,p in v.items():assert np.isfinite(p).all()
y=np.array([x['phase_loss'] for x in rr]);X=np.array([[x[k] for k in ['jerk','acceleration','speed','distance','duration']] for x in rr]);pp=np.zeros(len(rr))
for e in sorted(set(x['episode'] for x in rr)):
 test=np.array([x['episode']==e for x in rr]);train=~test;mu=X[train].mean(0);sd=X[train].std(0);sd[sd<1e-10]=1;A=np.c_[np.ones(sum(train)),(X[train]-mu)/sd];B=np.c_[np.ones(sum(test)),(X[test]-mu)/sd];reg=np.eye(A.shape[1]);reg[0,0]=0
 beta=np.linalg.lstsq(np.r_[A,reg],np.r_[y[train],np.zeros(A.shape[1])],rcond=None)[0];pp[test]=np.clip(np.einsum('ni,i->n',B,beta),0,100)
diff=float(np.max(abs(pp-np.array(pred['all']['arm']))));assert diff<1e-7
out={'phase_rows':504,'unique_runs':168,'starts':24,'finite_predictions':True,'independent_augmented_least_squares_max_difference':diff,'damage_formula_error':json.loads((P/'analysis.json').read_text())['attribution']['max_damage_formula_error']};(P/'validation.json').write_text(json.dumps(out,indent=2));print(out)
