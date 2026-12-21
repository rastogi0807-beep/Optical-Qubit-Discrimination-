import numpy as np, itertools, json,csv
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; F=P/'figures'; F.mkdir(exist_ok=True)
RNG=np.random.default_rng(20261217); MS=[4,6,8,12,16]; BOX=np.array([[.10,.35],[.05,.45],[.02,.20]]); NOM=BOX.mean(axis=1)
TRAIN=np.array(list(itertools.product(np.linspace(*BOX[0],5),BOX[1],BOX[2]))); TEST=RNG.uniform(BOX[:,0],BOX[:,1],(3000,3)); STRESS=RNG.uniform([0,0,0],[.55,.65,.30],(3000,3))
def norm(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def code(m):
 if m==4:return norm(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1.]]))
 if m==6:return np.r_[np.eye(3),-np.eye(3)]
 if m==8:return norm(np.array(list(itertools.product([-1.,1.],repeat=3))))
 if m==12:
  g=(1+np.sqrt(5))/2;return norm(np.array([np.roll([0.,a,b*g],k) for k in range(3) for a,b in itertools.product([-1.,1.],repeat=2)]))
 i=np.arange(m//2);z=(i+.5)/(m//2);th=i*np.pi*(3-np.sqrt(5));x=np.c_[np.sqrt(1-z*z)*np.cos(th),np.sqrt(1-z*z)*np.sin(th),z];return np.r_[x,-x]
def channel(r,pars):
 g,p,d=np.atleast_2d(pars).T;a=(1-d)*(1-p)*np.sqrt(1-g);b=(1-d)*(1-g);t=(1-d)*g
 return r[None,:,:]*np.stack([a,a,b],1)[:,None,:]+np.stack([0*t,0*t,t],1)[:,None,:]
def mat(r):
 x,y,z=np.moveaxis(r,-1,0);return np.stack([1+z,x-1j*y,x+1j*y,1-z],axis=-1).reshape(*r.shape[:-1],2,2)/2
def extract(E):
 a=np.trace(E,axis1=-2,axis2=-1).real/2;b=np.stack([E[...,0,1].real,-E[...,0,1].imag,(E[...,0,0]-E[...,1,1]).real/2],-1);return a,b
def pgm(s):
 A=mat(s);w,v=np.linalg.eigh(A.sum(axis=0));Q=(v*(1/np.sqrt(np.maximum(w,1e-14))))@v.conj().T;return extract(Q@A@Q)
def receiver(r,pars,lam=.2,init=None):
 s=channel(r,pars);m=len(r);k=len(s);C=np.zeros((k*m,3*m+2))
 for j in range(m):C[j::m,3*j:3*j+3]=s[:,j,:]
 C[:,-1]=-1;D=C.reshape(k,m,-1).mean(axis=1);D[:,-1]=0;D[:,-2]=-1
 A=np.zeros((3,3*m+2));A[:,:3*m]=np.tile(np.eye(3),(1,m));obj=np.r_[np.zeros(3*m),-(1-lam),-lam]
 x0=np.r_[np.zeros(3*m),0,0] if init is None else np.r_[init.ravel(),np.min(np.einsum('kij,ij->k',s,init)/m),np.min(np.einsum('kij,ij->ki',s,init))]
 def ball(x):return 1-np.sum(x[:-2].reshape(m,3)**2,axis=1)
 def bj(x):
  J=np.zeros((m,3*m+2));idx=np.arange(m);J[idx[:,None],3*idx[:,None]+np.arange(3)]=-2*x[:-2].reshape(m,3);return J
 res=minimize(lambda x:obj@x,x0,jac=lambda x:obj,method='SLSQP',constraints=[{'type':'eq','fun':lambda x:A@x,'jac':lambda x:A},{'type':'ineq','fun':ball,'jac':bj},{'type':'ineq','fun':lambda x:D@x,'jac':lambda x:D},{'type':'ineq','fun':lambda x:C@x,'jac':lambda x:C}],options={'ftol':1e-10,'maxiter':150})
 v=res.x[:-2].reshape(m,3);v-=v.mean(axis=0);v/=max(1,np.linalg.norm(v,axis=1).max());return v,res.success
def score(r,v,pars=TRAIN,lam=.2):
 a=np.einsum('kij,ij->ki',channel(r,pars),v);return (1-lam)*a.mean(axis=1).min()+lam*a.min()
def minangle(r):
 G=r@r.T;np.fill_diagonal(G,-1);return np.degrees(np.arccos(np.clip(G.max(),-1,1)))
def optimize(r,lam=.2,steps=20,seed=1):
 rng=np.random.default_rng(seed);m=len(r);cap=np.cos(np.deg2rad(.85*minangle(r)));v,ok=receiver(r,TRAIN,lam);hist=[score(r,v,lam=lam)];fails=int(not ok)
 for it in range(steps):
  n=300;c=np.repeat(r[None],n,axis=0);sig=.22*(.25+.75*(1-it/steps));c[:100]=np.einsum('nij,mj->nmi',Rotation.from_rotvec(rng.normal(0,sig,(100,3))).as_matrix(),r);c[100:200]=norm(c[100:200]+rng.normal(0,sig,(100,m,3)));c[200:]=norm(c[200:]*np.exp(rng.normal(0,sig,(100,1,3))))
  g=np.einsum('nmi,nji->nmj',c,c);i,j=np.triu_indices(m,1);c=c[np.max(g[:,i,j],axis=1)<=cap+1e-10]
  if len(c):
   g,p,d=TRAIN.T;a=(1-d)*(1-p)*np.sqrt(1-g);b=(1-d)*(1-g);t=(1-d)*g;A=np.stack([a,a,b],1);z=np.einsum('nmi,mi,ki->nkm',c,v,A)+t[None,:,None]*v[None,None,:,2];vals=(1-lam)*z.mean(axis=2).min(axis=1)+lam*z.min(axis=(1,2));k=vals.argmax()
   if vals[k]>hist[-1]+1e-10:r=c[k]
  v2,ok=receiver(r,TRAIN,lam,init=v);fails+=int(not ok);val=score(r,v2,lam=lam)
  if val>=score(r,v,lam=lam)-1e-10:v=v2
  hist.append(score(r,v,lam=lam))
 return r,v,np.array(hist),fails
def metrics(r,a,b,pars):
 s=channel(r,pars);W=np.maximum(a[None,None,:]+np.einsum('kmi,ji->kmj',s,b),0);assert np.max(np.abs(W.sum(axis=2)-1))<1e-7
 diag=np.diagonal(W,axis1=1,axis2=2);q=W.mean(axis=1);I=np.sum(W*np.log2(np.maximum(W,1e-300)/np.maximum(q[:,None,:],1e-300)),axis=(1,2))/len(r);return 1-diag.mean(axis=1),I,diag.min(axis=1),W
def entropy(r):
 l=(1+np.clip(np.linalg.norm(r,axis=-1),0,1))/2;return -l*np.log2(np.maximum(l,1e-300))-(1-l)*np.log2(np.maximum(1-l,1e-300))
def info_bounds(r,a,b):
 s=channel(r,NOM)[0];m=len(r);best=metrics(r,a,b,NOM)[1][0];rng=np.random.default_rng(777+m)
 for n in [2,3,4]:
  Z=rng.normal(size=(2000,n,2))+1j*rng.normal(size=(2000,n,2));E=Z[:,:,:,None]*Z[:,:,None,:].conj();S=E.sum(axis=1);w,u=np.linalg.eigh(S);Q=(u*(1/np.sqrt(w))[:,None,:])@u.conj().transpose(0,2,1);E=Q[:,None]@E@Q[:,None];aa,bb=extract(E);W=np.maximum(aa[:,None,:]+np.einsum('mi,nji->nmj',s,bb),0);I=(W*np.log2(np.maximum(W,1e-300)/np.maximum(W.mean(axis=1)[:,None,:],1e-300))).sum(axis=(1,2))/m;best=max(best,I.max())
 aa,bb=pgm(s);best=max(best,metrics(r,aa,bb,NOM)[1][0]);return float(best),float(entropy(s.mean(axis=0))-entropy(s).mean())
def radius(s):
 res=minimize(lambda x:x[3],np.r_[s.mean(axis=0),2.],method='SLSQP',constraints={'type':'ineq','fun':lambda x:x[3]-np.linalg.norm(s-x[:3],axis=1)},options={'ftol':1e-11,'maxiter':200});return np.linalg.norm(s-res.x[:3],axis=1).max()
def continuous_min(r,v):
 lo,hi=np.sqrt(1-BOX[0,::-1]);vals=[];means=[]
 for p,d in itertools.product(BOX[1],BOX[2]):
  A=(1-d)*(r[:,2]-1)*v[:,2];B=(1-d)*(1-p)*np.sum(r[:,:2]*v[:,:2],axis=1);C=(1-d)*v[:,2]
  def qmin(a,b,c):
   x=np.clip(np.divide(-b,2*a,out=np.full_like(np.asarray(a),lo,dtype=float),where=np.abs(a)>1e-15),lo,hi);return np.minimum(np.minimum(a*lo**2+b*lo+c,a*hi**2+b*hi+c),a*x*x+b*x+c)
  vals.append(qmin(A,B,C).min());means.append(float(qmin(A.mean(),B.mean(),C.mean())))
 return min(means),min(vals)
def main():
 rows=[];data={};records={};names=['Fixed ideal','Nominal PGM','Nominal balanced','Robust receiver','Joint robust','Joint mean-only']
 for m in MS:
  r0=code(m);a=np.ones(m)/m;vN,_=receiver(r0,NOM,.2);vR,_=receiver(r0,TRAIN,.2);candidates=[optimize(r0,.2,20,100*m+j) for j in range(2)];rr,v,h,f=max(candidates,key=lambda x:x[2][-1]);rm,vm,hm,fm=optimize(r0,0,20,500+m);ap,bp=pgm(channel(r0,NOM)[0]);ai,bi=pgm(r0);configs=[(r0,ai,bi),(r0,ap,bp),(r0,a,vN/m),(r0,a,vR/m),(rr,a,v/m),(rm,a,vm/m)];data[m]={};records[m]={'histories':[x[2].tolist() for x in candidates],'failures':[x[3] for x in candidates],'mean_only_history':hm.tolist(),'mean_only_failures':fm,'designs':{}}
  for name,(r,aa,bb) in zip(names,configs):
   e,i,c,w=metrics(r,aa,bb,TEST);en,inn,cn,wn=metrics(r,aa,bb,NOM);es,is_,cs,ws=metrics(r,aa,bb,STRESS);et,it,ct,wt=metrics(r,aa,bb,TRAIN);lb,chi=info_bounds(r,aa,bb) if name in ['Fixed ideal','Joint robust'] else (None,None);oracle=1-(1+radius(channel(r,NOM)[0]))/m;cert=continuous_min(r,bb*m) if np.allclose(aa,a) else (None,None)
   rows.append(dict(M=m,method=name,nominal_SER=float(en[0]),mean_SER=float(e.mean()),p95_SER=float(np.quantile(e,.95)),worst_test_SER=float(e.max()),train_worst_SER=float(et.max()),mean_MI=float(i.mean()),nominal_MI=float(inn[0]),worst_symbol=float(c.min()),stress_mean_SER=float(es.mean()),stress_p95_SER=float(np.quantile(es,.95)),angle=float(minangle(r)),oracle_SER=float(oracle),info_lower=lb,holevo=chi,continuous_worst_SER=None if cert[0] is None else 1-(1+cert[0])/m,continuous_min_symbol=None if cert[1] is None else (1+cert[1])/m));data[m][name]=(e,i,c,es,wn[0],r,aa,bb);records[m]['designs'][name]={'r':r.tolist(),'a':aa.tolist(),'b':bb.tolist()}
  print(m,[(x['method'],round(x['mean_SER'],5),round(x['worst_symbol'],5)) for x in rows if x['M']==m],flush=True)
 with open(P/'metrics.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (P/'designs.json').write_text(json.dumps(records,indent=2));np.savez_compressed(P/'scenarios.npz',training=TRAIN,test=TEST,stress=STRESS,nominal=NOM);plots(rows,data,records,names)
def plots(rows,data,records,names):
 plt.rcParams.update({'font.family':'serif','font.size':10,'axes.grid':True,'grid.alpha':.2,'axes.spines.top':False,'axes.spines.right':False});markers=['o','s','^','D','P','x'];colors=['#777777','#0072B2','#56B4E9','#009E73','#D55E00','#CC79A7']
 def save(fig,name):fig.tight_layout();fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
 def lines(key,ylab,name):
  fig,ax=plt.subplots(figsize=(5.9,3.1));
  for j,n in enumerate(names):ax.plot(MS,[next(x[key] for x in rows if x['M']==m and x['method']==n) for m in MS],marker=markers[j],color=colors[j],label=n,linewidth=1.4)
  ax.set(xlabel='Alphabet size M',ylabel=ylab,xticks=MS);ax.legend(fontsize=7,ncol=2);save(fig,name)
 for key,y,n in [('mean_SER','Mean symbol error rate','mean_ser'),('p95_SER','95th-percentile SER','tail_ser'),('worst_symbol','Worst conditional success','fairness'),('mean_MI','Measured information (bit/qubit)','mi'),('stress_p95_SER','Stress 95th-percentile SER','stress'),('angle','Minimum angle (degrees)','separation')]:lines(key,y,n)
 fig,ax=plt.subplots(figsize=(5.9,3.1));
 for m in MS:ax.plot(np.max(np.asarray(records[m]['histories']),axis=0),label=f'M={m}')
 ax.set(xlabel='Alternating iteration',ylabel='Robust objective');ax.legend(ncol=3,fontsize=8);save(fig,'convergence')
 fig,ax=plt.subplots(figsize=(5.9,3.1));
 for j,n in enumerate(names):e=np.sort(data[8][n][0]);ax.plot(e,np.arange(1,len(e)+1)/len(e),label=n,color=colors[j]);
 ax.set(xlabel='SER (M=8)',ylabel='Empirical CDF');ax.legend(fontsize=7,ncol=2);save(fig,'cdf')
 fig,ax=plt.subplots(figsize=(5.9,3.1));
 for n,ls in [('Fixed ideal','--'),('Joint robust','-')]:
  rs=[x for x in rows if x['method']==n];ax.plot(MS,[x['info_lower'] for x in rs],marker='o',ls=ls,label=n+' lower');ax.plot(MS,[x['holevo'] for x in rs],marker='s',ls=ls,label=n+' Holevo')
 ax.set(xlabel='Alphabet size M',ylabel='Information (bit/qubit)',xticks=MS);ax.legend(fontsize=7,ncol=2);save(fig,'bounds')
 fig,axs=plt.subplots(1,2,figsize=(6.5,2.9),subplot_kw={'projection':'3d'});u=np.linspace(0,2*np.pi,32);z=np.linspace(0,np.pi,16);X=np.outer(np.cos(u),np.sin(z));Y=np.outer(np.sin(u),np.sin(z));Z=np.outer(np.ones_like(u),np.cos(z));
 for ax,n in zip(axs,['Fixed ideal','Joint robust']):
  r=data[8][n][5];ax.plot_wireframe(X,Y,Z,color='.75',alpha=.25,linewidth=.4);ax.scatter(*r.T,c='#0072B2',s=32,depthshade=False);s=channel(r,NOM)[0];ax.scatter(*s.T,c='#D55E00',s=22,marker='^',depthshade=False);ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),title=n);ax.set_box_aspect((1,1,1));ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_zticks([-1,0,1]);ax.grid(False)
 save(fig,'bloch')
 fig,axs=plt.subplots(1,2,figsize=(6.5,2.9));
 for ax,n in zip(axs,['Nominal PGM','Joint robust']):
  im=ax.imshow(data[8][n][4],vmin=0,vmax=.3,cmap='viridis');ax.set(title=n,xlabel='Decision',ylabel='Input');ax.grid(False)
 fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='Probability');fig.savefig(F/'confusion.pdf',bbox_inches='tight');plt.close(fig)
 fig,ax=plt.subplots(figsize=(5.9,3.1));
 for n in ['Fixed ideal','Nominal PGM','Robust receiver','Joint robust','Joint mean-only']:
  rs=[x for x in rows if x['method']==n];ax.plot(MS,[x['nominal_SER']-x['oracle_SER'] for x in rs],marker='o',label=n)
 ax.set(xlabel='Alphabet size M',ylabel='Gap to unrestricted MED',xticks=MS);ax.legend(fontsize=7,ncol=2);save(fig,'oracle')
 fig,ax=plt.subplots(figsize=(6.5,2.1));ax.axis('off');labels=['Pure-state\nencoder','Composite CPTP\nchannel','Balanced\nPOVM','Symbol decision\n& information'];
 for j,lab in enumerate(labels):
  x=.02+j*.25;ax.text(x+.105,.65,lab,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.45',fc='#eaf2f8',ec='#305777'),fontsize=9)
  if j<3:ax.annotate('',xy=(x+.245,.65),xytext=(x+.21,.65),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->',lw=1.3))
 ax.text(.5,.19,'Offline: uncertainty grid → receiver solve ↔ feasible constellation search',ha='center',transform=ax.transAxes,fontsize=9);save(fig,'architecture')
if __name__=='__main__':main()
