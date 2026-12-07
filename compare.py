import numpy as np,pandas as pd,torch,time
from scipy.sparse import diags,kron
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator
from numpy.polynomial.legendre import leggauss
from pathlib import Path
from basis import problem
out=Path(__file__).parent; torch.set_num_threads(1); torch.set_default_dtype(torch.float64); rows=[]
for name in ['multiscale','2d']:
 d=1 if name=='multiscale' else 2
 t=np.linspace(0,1,4001)[:,None] if d==1 else np.stack(np.meshgrid(np.linspace(0,1,81),np.linspace(0,1,81)),axis=-1).reshape(-1,2); ut,bt,*_=problem(name,t)
 for n in ([32,64,128] if d==1 else [16,32,64]):
  start=time.perf_counter(); h=1/n; q,w=leggauss(5); z=(q+1)/2; w=w/2
  K=diags([-np.ones(n-2),2*np.ones(n-1),-np.ones(n-2)],[-1,0,1])/h; M=diags([np.ones(n-2),4*np.ones(n-1),np.ones(n-2)],[-1,0,1])*h/6
  def load(k):
   x=(np.arange(n)[:,None]+z)*h; f=np.sin(k*np.pi*x); l=np.zeros(n+1); l[:-1]+=h*(f@(w*(1-z))); l[1:]+=h*(f@(w*z)); return l[1:-1]
  a,b=load(1),load(9)
  if d==1: sol=spsolve(K.tocsc(),np.pi**2*(a+8.1*b)); grid=np.pad(sol,1)
  else: sol=spsolve((kron(K,M)+kron(M,K)).tocsc(),np.pi**2*(2*np.kron(a,a)+9*np.kron(b,load(3)))); grid=np.pad(sol.reshape(n-1,n-1),1)
  elapsed=time.perf_counter()-start; pred=RegularGridInterpolator((np.linspace(0,1,n+1),)*d,grid)(t); rows.append([name,-1,'FEM',n,(n-1)**d,np.linalg.norm(pred-ut)/np.linalg.norm(ut),np.nan,elapsed]); print(rows[-1],flush=True)
 for seed in range(3,6):
  torch.manual_seed(seed); rng=np.random.default_rng(seed); x=torch.tensor(rng.random((1000,d)),requires_grad=True); f=torch.tensor(problem(name,x.detach().numpy())[1]); net=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,1)); opt=torch.optim.Adam(net.parameters(),lr=.003)
  def evaluate(x):
   u=net(x).flatten()*torch.prod(x*(1-x),dim=1); g=torch.autograd.grad(u.sum(),x,create_graph=True)[0]; lap=sum(torch.autograd.grad(g[:,i].sum(),x,create_graph=True)[0][:,i] for i in range(d)); return u,-lap
  def closure():
   opt.zero_grad(); x.grad=None; _,p=evaluate(x); loss=((p-f)**2).mean()/f.square().mean(); loss.backward(); return loss
  start=time.perf_counter()
  for _ in range(1000): closure(); opt.step()
  opt=torch.optim.LBFGS(net.parameters(),max_iter=300,line_search_fn='strong_wolfe'); opt.step(closure); elapsed=time.perf_counter()-start
  u,p=evaluate(torch.tensor(t,requires_grad=True)); pred=u.detach().numpy(); rr=p.detach().numpy()-bt; rows.append([name,seed,'PINN',0,sum(p.numel() for p in net.parameters()),np.linalg.norm(pred-ut)/np.linalg.norm(ut),np.linalg.norm(rr)/np.linalg.norm(bt),elapsed]); print(rows[-1],flush=True)
  pd.DataFrame(rows,columns=['problem','seed','method','mesh_n','dof','relative_l2','test_residual','seconds']).to_csv(out/'comparison.csv',index=False)
