import numpy as np,pandas as pd,time
from pathlib import Path
from numpy.polynomial import Polynomial as P
p=P([1,-1])**6*P([3,18,35])/3
out=Path(__file__).parent

def basis(x,c,R,e,adv):
 t=x[:,None,:]-c; r=np.linalg.norm(t,axis=2)/R; z=np.minimum(r,1); h=p(z); hp=p.deriv()(z); hpp=p.deriv(2)(z); mask=r<1; h*=mask; hp*=mask; hpp*=mask
 grad=hp[:,:,None]*t/(R[None,:,None]**2*np.maximum(r[:,:,None],1e-30)); lap=(hpp+(x.shape[1]-1)*np.where(r>1e-12,hp/np.maximum(r,1e-30),p.deriv(2)(0)))/R**2
 d=np.prod(x*(1-x),axis=1); dg=np.stack([(1-2*x[:,i])*np.prod(np.delete(x*(1-x),i,axis=1),axis=1) for i in range(x.shape[1])],axis=1); dl=-2*sum(np.prod(np.delete(x*(1-x),i,axis=1),axis=1) for i in range(x.shape[1])); return d[:,None]*h,-e*(d[:,None]*lap+2*np.einsum('md,mnd->mn',dg,grad)+dl[:,None]*h)+adv*(d[:,None]*grad[:,:,0]+dg[:,0,None]*h)

def problem(name,x):
 a=x[:,0]; e=.01 if name=='layer' else 1.; adv=float(name=='layer');
 if adv: return a-(np.exp((a-1)/e)-np.exp(-1/e))/(1-np.exp(-1/e)),np.ones(len(a)),e,adv
 u=np.sin(np.pi*a); v=.1*np.sin(9*np.pi*a); f=np.pi**2*(u+81*v)
 if x.shape[1]==2:
  y=x[:,1]; u=u*np.sin(np.pi*y); v=v*np.sin(3*np.pi*y); f=np.pi**2*(2*u+90*v)
 return u+v,f,e,adv

def run():
 rows=[]; history=[]
 for name in ['multiscale','layer','2d']:
  d=2 if name=='2d' else 1; budget=65 if d==2 else 40
  for seed in range(3):
   rng=np.random.default_rng(seed)
   def sample(n):
    x=rng.random((n,d));
    if name=='layer': x[:n//2,0]=1-(rng.random(n//2)**3)
    return x
   x=sample(650); v=sample(500); t=np.linspace(0,1,4001)[:,None] if d==1 else np.stack(np.meshgrid(np.linspace(0,1,81),np.linspace(0,1,81)),axis=-1).reshape(-1,2)
   _,b,e,adv=problem(name,x); _,bv,*_=problem(name,v); ut,bt,*_=problem(name,t)
   if d==1:
    centers=np.unique(np.r_[np.linspace(.005,.995,100),1-np.geomspace(.0005,.15,45)]); c=np.repeat(centers,8)[:,None]; R=np.tile([.003,.008,.016,.032,.064,.128,.256,.512],len(centers)); initc=np.linspace(.05,.95,12)[:,None]; initR=np.full(12,.25)
   else:
    centers=np.stack(np.meshgrid(np.linspace(.03,.97,15),np.linspace(.03,.97,15)),axis=-1).reshape(-1,2); c=np.repeat(centers,4,axis=0); R=np.tile([.08,.16,.32,.64],len(centers)); initc=np.stack(np.meshgrid(np.linspace(.15,.85,4),np.linspace(.15,.85,4)),axis=-1).reshape(-1,2); initR=np.full(16,.4)
   c=np.vstack([initc,c]); R=np.r_[initR,R]; _,A=basis(x,c,R,e,adv); _,V=basis(v,c,R,e,adv); T,AT=basis(t,c,R,e,adv); scale=np.maximum(np.linalg.norm(A,axis=0),1e-12); A/=scale; V/=scale; T/=scale; AT/=scale
   for method in ['residual','spectral','spectral_guard']:
    start=time.perf_counter(); ids=list(range(len(initR)))
    def fit(ids):
     U,s,W=np.linalg.svd(A[:,ids],full_matrices=False); keep=s>=s[0]*.002; w=W[keep].T@((U[:,keep].T@b)/s[keep]); return U,s,keep,w
    while True:
     U,s,keep,w=fit(ids); res=b-A[:,ids]@w; val=np.linalg.norm(V[:,ids]@w-bv); history.append([name,seed,method,len(ids),val/np.linalg.norm(bv)])
     if len(ids)>=budget: break
     stable=U[:,keep]; Z=A-stable@(stable.T@A); weak=U[:,~keep]@(U[:,~keep].T@b); target=res if method=='residual' else res+2*weak; score=(target@Z)**2/(np.sum(Z*Z,axis=0)+.001); score[ids]=-np.inf
     found=False
     for j in np.argsort(score)[-24:][::-1]:
      trial=ids+[int(j)]; _,ss,kk,ww=fit(trial)
      if method=='spectral_guard' and (np.linalg.norm(V[:,trial]@ww-bv)>val or ss[0]/ss[-1]>1e5): continue
      ids=trial; found=True; break
     if not found: break
    pred=T[:,ids]@w; rows.append([name,seed,method,len(ids),np.linalg.norm(pred-ut)/np.linalg.norm(ut),np.max(abs(pred-ut)),np.linalg.norm(AT[:,ids]@w-bt)/np.linalg.norm(bt),s[0]/s[-1],s[0]/s[keep][-1],time.perf_counter()-start]); print(rows[-1],flush=True)
 df=pd.DataFrame(rows,columns=['problem','seed','method','neurons','relative_l2','max_error','test_residual','raw_condition','effective_condition','seconds']); df.to_csv(out/'results.csv',index=False); df.groupby(['problem','method']).mean(numeric_only=True).to_csv(out/'summary.csv'); pd.DataFrame(history,columns=['problem','seed','method','neurons','validation_residual']).to_csv(out/'history.csv',index=False)
if __name__=='__main__':run()
