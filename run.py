from argparse import ArgumentParser
import numpy as np,pandas as pd,time
from pathlib import Path
from basis import basis,problem
out=Path(__file__).parent

def run(output_dir=None, *, capture=False):
 """Replay the benchmark and optionally save predictions and selected geometry."""
 destination=Path(output_dir) if output_dir is not None else out
 destination.mkdir(parents=True,exist_ok=True)
 initial_rows=[]
 if capture:
  (destination/'solutions').mkdir(exist_ok=True)
 rows=[]; hist=[]
 for name in ['multiscale','2d','ill_conditioned']:
  d=2 if name=='2d' else 1; budget=100 if d==2 else 55
  for seed in range(3,6):
   rng=np.random.default_rng(seed); x=rng.random((1000,d)); v=rng.random((700,d)); t=np.linspace(0,1,4001)[:,None] if d==1 else np.stack(np.meshgrid(np.linspace(0,1,81),np.linspace(0,1,81)),axis=-1).reshape(-1,2)
   _,b,e,adv=problem(name,x); _,bv,*_=problem(name,v); ut,bt,*_=problem(name,t)
   if d==1:
    centers=np.linspace(.005,.995,100)[:,None]; radii=[.025,.05,.1,.2,.4,.8]; ic=np.linspace(.05,.95,12)[:,None]; ir=np.full(12,.25)
    if name=='ill_conditioned': ic=np.vstack([ic,ic[:6]+10**(-3-seed)]); ir=np.r_[ir,ir[:6]]
   else:
    centers=np.stack(np.meshgrid(np.linspace(.03,.97,17),np.linspace(.03,.97,17)),axis=-1).reshape(-1,2); radii=[.12,.24,.48,.8,1.2]; ic=np.stack(np.meshgrid(np.linspace(.15,.85,4),np.linspace(.15,.85,4)),axis=-1).reshape(-1,2); ir=np.full(16,.4)
   c=np.vstack([ic,np.repeat(centers,len(radii),axis=0)]); R=np.r_[ir,np.tile(radii,len(centers))]; F,A=basis(x,c,R,e,adv); _,V=basis(v,c,R,e,adv); scale=np.maximum(np.linalg.norm(A,axis=0),1e-12); A/=scale; V/=scale; F/=scale; G=A.T@A; h=A.T@b; lam=.02; cap=1000.; bn=np.linalg.norm(b); vn=np.linalg.norm(bv)
   def fit(ids):
    U,s,W=np.linalg.svd(A[:,ids],full_matrices=False); w=W.T@((s/(s*s+lam*lam))*(U.T@b)); res=b-A[:,ids]@w; val=np.linalg.norm(V[:,ids]@w-bv)/vn; obj=(res@res+lam*lam*(w@w))/bn**2; return U,s,W,w,res,val,obj
   def candidates(ids,beta):
    U,s,W,w,res,val,obj=fit(ids); omega=lam**2/(s*s+lam**2); proj=U.T@A; den=np.maximum(np.diag(G)-np.sum((1-omega)[:,None]*proj**2,axis=0),0)+lam**2; defect=U@(omega*(U.T@b)); score=((res+beta*defect)@A)**2/den; score[ids]=-np.inf; return np.argsort(score)[::-1]
   def feasible(ids):
    ev=np.linalg.eigvalsh(G[np.ix_(ids,ids)]); return ev[0]>ev[-1]/cap**2
   for method in ['ridge_exchange','spectral_exchange','adaptive_ridge','adaptive_spectral','adaptive_block']:
    start=time.perf_counter(); ids=[]; swaps=0; lam=.02; beta=2 if 'spectral' in method else 0
    for j in range(len(ir)):
     if feasible(ids+[j]): ids.append(j)
    screened=ids.copy()
    for step in range(budget+6):
     if method.startswith('adaptive'):
      bestlam=lam; bestval=float('inf')
      for ll in [.002,.01,.02,.05]:
       lam=ll; vv=fit(ids)[5]
       if vv<bestval: bestval=vv; bestlam=ll
      lam=bestlam
      if method in ['adaptive_spectral','adaptive_block']:
       uu,ss,ww,coef,rr,_,_=fit(ids); dd=uu@((lam**2/(ss**2+lam**2))*(uu.T@b)); beta=min(2.,np.linalg.norm(rr)/(np.linalg.norm(dd)+1e-15))
     U,s,W,w,res,val,obj=fit(ids); hist.append([name,seed,method,step,len(ids),val,s[0]/s[-1],obj,swaps,lam,beta]); chosen=None
     if len(ids)<budget:
      for j in candidates(ids,beta):
       if j in ids: continue
       if feasible(ids+[int(j)]): chosen=ids+[int(j)]; break
     if chosen is not None: ids=chosen; continue
     if method=='guarded_ridge' or swaps>=6: break
     # Both exchange methods use identical shortlist and acceptance budgets.
     omega=lam**2/(s*s+lam**2); importance=np.abs(w)*np.linalg.norm(F[:,ids],axis=0); redundancy=(W.T**2)@omega
     removal=redundancy/(importance+1e-12) if beta else 1/(importance+1e-12)
     best=None; bestobj=obj
     for k in np.argsort(removal)[-3:]:
      reduced=ids[:k]+ids[k+1:]
      for j in candidates(reduced,beta)[:8]:
       if j in ids: continue
       trial=reduced+[int(j)]
       if not feasible(trial): continue
       _,ss,_,ww,_,vv,oo=fit(trial)
       if oo<bestobj*(1-1e-7) and vv<=val and ss[0]/ss[-1]<=cap:
        best=trial; bestobj=oo
     if method=='adaptive_block' and len(ids)>3:
      ks=np.argsort(removal)[-2:]; reduced=[j for k,j in enumerate(ids) if k not in ks]; pool=[int(j) for j in candidates(reduced,beta) if j not in ids][:6]
      from itertools import combinations
      for pair in combinations(pool,2):
       trial=reduced+list(pair)
       if not feasible(trial): continue
       _,ss,_,ww,_,vv,oo=fit(trial)
       if oo<bestobj*(1-1e-7) and vv<=val and ss[0]/ss[-1]<=cap:
        best=trial; bestobj=oo
     if best is None: break
     ids=best; swaps+=1
    U,s,W,w,res,val,obj=fit(ids); T,AT=basis(t,c[ids],R[ids],e,adv); pred=(T/scale[ids])@w; rr=(AT/scale[ids])@w-bt
    rows.append([name,seed,method,len(ids),np.linalg.norm(pred-ut)/np.linalg.norm(ut),np.linalg.norm(rr)/np.linalg.norm(bt),s[0]/s[-1],val,swaps,time.perf_counter()-start,lam,beta]); print(rows[-1],flush=True)
    if capture:
     np.savez_compressed(
      destination/'solutions'/f'{name}_{seed}_{method}.npz',
      points=t, exact=ut, approximation=pred, forcing=bt, residual=rr,
      feature_ids=ids, centers=c[ids], radii=R[ids], column_scales=scale[ids],
      coefficients=w/scale[ids], singular_values=s, initial_ids=screened,
      regularization=lam, spectral_weight=beta,
     )
   if capture:
    proposed=A[:, :len(ir)]
    accepted=A[:, screened]
    initial_rows.append([
     name,seed,len(ir),len(screened),
     np.linalg.cond(proposed),np.linalg.cond(accepted),
    ])
 df=pd.DataFrame(rows,columns=['problem','seed','method','neurons','relative_l2','test_residual','raw_condition','validation_residual','swaps','seconds','lambda','beta']); df.to_csv(destination/'results.csv',index=False); df.groupby(['problem','method']).mean(numeric_only=True).to_csv(destination/'summary.csv'); pd.DataFrame(hist,columns=['problem','seed','method','step','neurons','validation_residual','raw_condition','objective','swaps','lambda','beta']).to_csv(destination/'history.csv',index=False)
 if capture:
  columns=['problem','seed','proposed','retained','condition_before','condition_after']
  pd.DataFrame(initial_rows,columns=columns).to_csv(destination/'initial_screening.csv',index=False)
if __name__=='__main__':
    parser = ArgumentParser(description="Run the radial-feature Poisson benchmark.")
    parser.add_argument("--output-dir", type=Path, default=out,
                        help="Directory for generated CSVs and optional solution files.")
    parser.add_argument("--capture", action="store_true",
                        help="Save pointwise solutions, geometry and initialization diagnostics.")
    args = parser.parse_args()
    run(args.output_dir, capture=args.capture)
