"""Reviewer extensions. Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
All channel results are analytic Born probabilities, synthetic only."""
from simulate import *
from scipy.optimize import linprog
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import time
import platform
from importlib.metadata import version
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT=P/'extended'; OUT.mkdir(exist_ok=True)
S0=np.load(P/'scenarios.npz'); TEST=S0['test']; TRAIN=S0['training']; NOM=S0['nominal']; STRESS=S0['stress']; 
OLD=json.loads((P/'designs.json').read_text())
EPS=2e-7

# Exact continuous separation oracle, including witness channel.
# r shape (...,M,3); b and a shared across all candidates.
def exact(r,a,b, witnesses=False):
    lo,hi=np.sqrt(1-BOX[0,::-1]); r=np.asarray(r); a=np.asarray(a); b=np.asarray(b)
    T=(r[...,:2]*b[:,:2]).sum(-1); Z=(r[...,2]-1)*b[:,2]
    best_u=np.full(r.shape[:-2],np.inf); best_w=np.full(r.shape[:-2],np.inf)
    if witnesses: pu=pw=None
    for p,d in itertools.product(BOX[1],BOX[2]):
        A=(1-d)*Z; B=(1-d)*(1-p)*T; C=a+(1-d)*b[:,2]; C=np.broadcast_to(C,A.shape)
        def minquad(A,B,C):
            root=np.clip(np.divide(-B,2*A,out=np.full_like(A,lo),where=np.abs(A)>1e-15),lo,hi)
            xs=np.stack([np.full_like(A,lo),np.full_like(A,hi),root],axis=-1)
            val=A[...,None]*xs**2+B[...,None]*xs+C[...,None]
            idx=val.argmin(-1)
            return np.take_along_axis(val,idx[...,None],-1)[...,0],np.take_along_axis(xs,idx[...,None],-1)[...,0]
        u,xu=minquad(A.mean(-1),B.mean(-1),C.mean(-1))
        wv,xw=minquad(A,B,C); j=wv.argmin(-1); w=wv.min(-1)
        if witnesses:
            if u<best_u: pu=np.array([1-float(xu)**2,p,d])
            if w<best_w: pw=np.array([1-float(xw[j])**2,p,d])
        best_u=np.minimum(best_u,u); best_w=np.minimum(best_w,w)
    return (float(best_u),float(best_w),pu,pw) if witnesses else (best_u,best_w)

def evaluate(r,a,b):
    u,w=exact(r,a,b)
    e,i,c,W=metrics(r,a,b,TEST)
    assert np.min(a-np.linalg.norm(b,axis=-1))>=-1e-8
    assert np.max(np.abs(b.sum(0)))<1e-8 and abs(a.sum()-1)<1e-8
    assert e.max() <= 1-u+1e-8 and c.min()>=w-1e-8
    Q=W.mean(axis=0); q=Q.mean(0)
    pooled=(Q*np.log2(np.maximum(Q,1e-300)/np.maximum(q,1e-300))).sum()/len(r)
    en,im,_,_=metrics(r,a,b,NOM)
    return dict(mean_SER=e.mean(),p95_SER=np.quantile(e,.95),cert_SER=1-u,cert_symbol=w,mean_MI=i.mean(),pooled_MI=pooled,nominal_SER=en[0],nominal_MI=im[0],angle=minangle(r))
def receiver_exchange(r,lam,init=None):
    """Balanced solver, add worst mean and symbol witness to finite scenario set."""
    pars=TRAIN.copy(); m=len(r); a=np.ones(m)/m; calls=0; failures=0
    for it in range(12):
        v,ok=receiver(r,pars,lam,init); calls+=1; failures+=not ok
        b=v/m; u,w,pu,pw=exact(r,a,b,True)
        diag=a+np.einsum('kij,ij->ki',channel(r,pars),b)
        gap=(1-lam)*(diag.mean(1).min()-u)+lam*(diag.min()-w)
        if max(diag.mean(1).min()-u,diag.min()-w)<EPS:break
        pars=np.unique(np.vstack([pars,pu,pw]),axis=0);init=v
    return v,calls,failures,float(gap),len(pars)
def opt_cont(r,lam,seed,steps=20,n=300,factor=.85,rotation_only=False):
    rng=np.random.default_rng(seed); m=len(r); a=np.ones(m)/m
    cap=np.cos(np.deg2rad(factor*minangle(r)))
    v,calls,fail,gap,ng=receiver_exchange(r,lam); b=v/m
    u,w=exact(r,a,b); hist=[float((1-lam)*u+lam*w)]
    for it in range(steps):
        sig=.22*(.25+.75*(1-it/steps)); c=np.repeat(r[None],n,axis=0); k=n if rotation_only else n//3
        c[:k]=np.einsum('nij,mj->nmi',Rotation.from_rotvec(rng.normal(0,sig,(k,3))).as_matrix(),r)
        if not rotation_only:
            c[k:2*k]=norm(c[k:2*k]+rng.normal(0,sig,(k,m,3)))
            c[2*k:]=norm(c[2*k:]*np.exp(rng.normal(0,sig,(n-2*k,1,3))))
        g=np.einsum('nmi,nji->nmj',c,c); ii,jj=np.triu_indices(m,1); c=c[np.max(g[:,ii,jj],axis=1)<=cap+1e-10]
        if len(c):
            uu,ww=exact(c,a,b); vals=(1-lam)*uu+lam*ww; j=vals.argmax()
            if vals[j]>hist[-1]+1e-10:r=c[j]
        v2,ct,fl,gap,ng=receiver_exchange(r,lam,v);calls+=ct;fail+=fl
        uu,ww=exact(r,a,v2/m); val=(1-lam)*uu+lam*ww
        u,w=exact(r,a,b); cur=(1-lam)*u+lam*w
        if val>=cur-1e-10:v=v2;b=v/m;cur=val
        hist.append(float(cur))
    return r,a,b,hist,calls,fail
def task(args):
    m,lam,seed,fac,rotation_only,geom=args
    r=code(m)
    if geom=='antiprism':
        z=np.sqrt(1/(1+2*np.sqrt(2))); th=np.arange(4)*np.pi/2
        r=np.vstack([np.c_[np.sqrt(1-z*z)*np.cos(th),np.sqrt(1-z*z)*np.sin(th),np.full(4,z)],np.c_[np.sqrt(1-z*z)*np.cos(th+np.pi/4),np.sqrt(1-z*z)*np.sin(th+np.pi/4),np.full(4,-z)]])
    rr,a,b,h,ct,fl=opt_cont(r,lam,seed,20,300,fac,rotation_only)
    met=evaluate(rr,a,b)
    return dict(M=m,lam=lam,seed=seed,factor=fac,rotation_only=rotation_only,geometry=geom,objective=h[-1],calls=ct,failures=fl,**met,r=rr.tolist(),a=a.tolist(),b=b.tolist(),history=h)

def lp_cert(r,eps_trace=1.,lam=.2,tau=None,baseline=None,tol=2e-7):
    """Outer LP relaxes SOC using support halfspaces; exact continuous lower bound.
    Objective upper bound from finite linear relaxation; numerical not interval-certified."""
    m=len(r); n=4*m+2; pars=TRAIN.copy()
    bounds=[(max(0,(1-eps_trace)/m),min(1,(1+eps_trace)/m))]*m+[(-1,1)]*(3*m)+[(0,1),(0,1)]
    if eps_trace==1.:bounds[:m]=[(0,1)]*m  # unrestricted trace
    if tau is not None:bounds[-1]=(tau,1)
    Aeq=np.zeros((4,n)); Aeq[0,:m]=1
    for i in range(m):Aeq[1:,m+3*i:m+3*i+3]=np.eye(3)
    beq=np.array([1,0,0,0]); c=np.zeros(n);c[-2:]=[-(1-lam),-lam]
    dirs=[list(np.vstack([np.eye(3),-np.eye(3)])) for j in range(m)]
    best=None; low=-np.inf; trace=[]
    if baseline is not None:
        aa,bb=baseline;u,w=exact(r,aa,bb);
        if tau is None or w>=tau-1e-10: best=(aa,bb);low=(1-lam)*u+lam*w
    for it in range(180):
        rows=[]
        for j in range(m):
            for vec in dirs[j]:
                row=np.zeros(n);row[j]=-1;row[m+3*j:m+3*j+3]=vec;rows.append(row)
        for s in channel(r,pars):
            D=np.zeros((m,n))
            D[np.arange(m),np.arange(m)]=-1
            for j in range(m):D[j,m+3*j:m+3*j+3]=-s[j]
            mean=D.mean(0);mean[-2]=1;rows.append(mean)
            D[:,-1]=1;rows.extend(D)
        A=np.array(rows)
        res=linprog(c,A_ub=A,b_ub=np.zeros(len(A)),A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:raise RuntimeError(res.message)
        x=res.x; aa=x[:m].copy();bb=x[m:-2].reshape(m,3).copy()
        upper=-float(res.fun); raw=bb.copy()
        # Mixing with the zero-vector POVM after enforcing sum zero preserves trace bounds.
        bb-=bb.mean(0); norms=np.linalg.norm(bb,axis=1)
        scale=min(1.,float(np.min(np.divide(aa,norms,out=np.full_like(aa,np.inf),where=norms>1e-14))))
        bb*=max(0,scale)*(1-1e-12)
        u,w,pu,pw=exact(r,aa,bb,True)
        if tau is not None and w<tau and baseline is not None:
            # Mix with strictly feasible known baseline if available.
            a0,b0=baseline;u0,w0=exact(r,a0,b0)
            if w0>tau:
                t=min(1.,max(0.,(tau-w)/(w0-w)+1e-10))
                aa=(1-t)*aa+t*a0;bb=(1-t)*bb+t*b0
                u,w=exact(r,aa,bb)
        val=(1-lam)*u+lam*w
        if (tau is None or w>=tau-1e-10) and val>low:best=(aa.copy(),bb.copy());low=val
        trace.append(dict(iteration=it,upper=upper,lower=low,scenarios=len(pars),cuts=sum(map(len,dirs))))
        if best is not None and upper-low<=tol:break
        for j,vec in enumerate(raw):
            nn=np.linalg.norm(vec)
            if nn>x[j]+1e-10:dirs[j].append(vec/nn)
        _,_,pu,pw=exact(r,x[:m],raw,True)
        pars=np.unique(np.vstack([pars,pu,pw]),axis=0)
    if best is None:raise RuntimeError('no feasible lower bound')
    return *best,upper,low,trace

def mi(W):
    return (W*np.log2(np.maximum(W,1e-300)/np.maximum(W.mean(0),1e-300))).sum()/len(W)
def information_opt(r,a,b,seed):
    s=channel(r,NOM)[0]; rng=np.random.default_rng(seed)
    def projective(q):
        t,p=q;v=np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
        aa=np.ones(2)/2;bb=np.stack([v,-v])/2;return aa,bb
    starts=[(0,0),(np.pi/2,0),(np.pi/2,np.pi/2)]+[tuple(y) for y in rng.uniform([0,0],[np.pi,2*np.pi],(21,2))]
    def score(ab):
        aa,bb=ab;return mi(np.maximum(aa+s@bb.T,0))
    bp=max([projective(minimize(lambda x:-score(projective(x)),q,method='BFGS',options={'gtol':1e-8,'maxiter':200}).x) for q in starts],key=score)
    best=max([(a,b),bp,pgm(s)],key=score); project=score(bp); random_lower=score(best)
    per=[]; witness=[]
    for n in [2,3,4]:
        def frame(x):
            Z=x[:2*n].reshape(n,2)+1j*x[2*n:].reshape(n,2)
            E=Z[:,:,None]*Z[:,None,:].conj(); S=E.sum(0); w,U=np.linalg.eigh(S)
            Q=(U*(1/np.sqrt(np.maximum(w,1e-14))))@U.conj().T
            return extract(Q@E@Q)
        # identical 2,000 random starts per size, then refine best 12.
        X=rng.normal(size=(2000,4*n)); vals=np.array([score(frame(x)) for x in X])
        random_lower=max(random_lower,float(vals.max()))
        for idx in np.argsort(vals)[-12:]:
            ab=frame(X[idx]);res=minimize(lambda x:-score(frame(x)),X[idx],method='L-BFGS-B',options={'maxiter':200,'ftol':1e-13,'gtol':1e-8})
            opt=frame(res.x)
            if score(opt)>score(ab):ab=opt
            if score(ab)>score(best):best=ab
        per.append(score(best))
    aa,bb=best
    assert abs(aa.sum()-1)<1e-9 and np.linalg.norm(bb.sum(0))<1e-9 and (aa-np.linalg.norm(bb,axis=1)).min()>-1e-9
    chi=entropy(s.mean(0))-entropy(s).mean()
    assert score(best)<=chi+1e-9
    return dict(projective=project,random_lower=random_lower,optimized_lower=score(best),holevo=chi,a=aa.tolist(),b=bb.tolist())

def main():
    jobs=[(m,l,20261220+1000*m+j,.85,False,'reference') for m in MS for l in [0.,.2] for j in range(20)]
    jobs += [(8,.2,20261220+8000+j,f,False,'reference') for f in [.7,.8,.9,.95,1.] for j in range(5)]
    jobs += [(8,.2,20261220+8000+j,1.,True,geom) for geom in ['reference','antiprism'] for j in range(5)]
    with ProcessPoolExecutor(max_workers=7) as ex:
        rows=[]
        for i,x in enumerate(ex.map(task,jobs)):
            rows.append(x)
            if (i+1)%20==0:print('searches',i+1,'/',len(jobs),flush=True)
    (OUT/'search_designs.json').write_text(json.dumps(rows))
    pd.DataFrame([{k:v for k,v in row.items() if k not in ['r','a','b','history']} for row in rows]).to_csv(OUT/'multistart.csv',index=False)
    mainrows=[x for x in rows if x['factor']==.85 and not x['rotation_only'] and x['geometry']=='reference']
    best={m:max([x for x in mainrows if x['M']==m and x['lam']==.2],key=lambda x:x['objective']) for m in MS}
    comparisons=[]; designs=[]; convergence=[]; info=[]
    def append(m,name,r,a,b,**kw):
        comparisons.append(dict(M=m,method=name,**evaluate(r,a,b),**kw));designs.append(dict(M=m,method=name,r=r.tolist(),a=a.tolist(),b=b.tolist()))
    r=np.array([[0,0,1.],[0,0,-1.]])
    append(2,'Binary axial',r,np.ones(2)/2,r/2)
    for m in MS:
        print('LP and MI',m,flush=True)
        for nm in ['Fixed ideal','Robust receiver','Joint robust']:
            dd=OLD[str(m)]['designs'][nm];r,a,b=map(np.array,[dd['r'],dd['a'],dd['b']]);append(m,'Original '+nm,r,a,b)
        rr,aa,bb=map(np.array,[best[m]['r'],best[m]['a'],best[m]['b']]); ur,wr=exact(rr,aa,bb);append(m,'Continuous joint balanced',rr,aa,bb,objective=.8*ur+.2*wr)
        for label,r in [('Reference',code(m)),('Joint geometry',rr)]:
            for eps in [0.,.25,.5,1.]:
                base=(aa,bb) if label=='Joint geometry' else (np.ones(m)/m,code(m)/m)
                a,b,upper,lower,trace=lp_cert(r,eps,baseline=base)
                append(m,f'{label} trace {eps:g}',r,a,b,objective=lower,upper=upper,gap=upper-lower,trace_tolerance=eps)
                for t in trace:convergence.append(dict(M=m,geometry=label,eps=eps,**t))
        # Hard fairness at baseline certified floor, fixed joint geometry: use reference family separately
        ar=np.ones(m)/m;br=code(m)/m;_,tau=exact(code(m),ar,br);tau-=1e-7
        a,b,up,low,trace=lp_cert(code(m),1.,lam=0.,tau=tau,baseline=(ar,br))
        append(m,'Reference hard fairness',code(m),a,b,objective=low,upper=up,gap=up-low,threshold=tau)
        # test if joint geometry is feasible via maximin first.
        a1,b1,up1,low1,tr=lp_cert(rr,1.,lam=1.)
        if low1>=tau+1e-10:
            a,b,up,low,trace=lp_cert(rr,1.,lam=0.,tau=tau,baseline=(a1,b1))
            append(m,'Joint hard fairness',rr,a,b,objective=low,upper=up,gap=up-low,threshold=tau)
        else:
            append(m,'Joint maximin (fairness feasibility)',rr,a1,b1,objective=low1,upper=up1,gap=up1-low1,threshold=tau)
        for name,r,a,b in [('Continuous joint',rr,aa,bb),('Reference',code(m),ar,br)]:
            info.append(dict(M=m,geometry=name,**information_opt(r,a,b,20261300+m)))
    pd.DataFrame(comparisons).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(convergence).to_csv(OUT/'lp_trace.csv',index=False)
    (OUT/'receiver_designs.json').write_text(json.dumps(designs))
    (OUT/'information_designs.json').write_text(json.dumps(info))
    pd.DataFrame([{k:v for k,v in row.items() if k not in ['a','b']} for row in info]).to_csv(OUT/'information.csv',index=False)
    # physical mismatch: independent port efficiencies, explicitly record erasures, and rotations.
    phys=[]
    m=8; dd=next(x for x in designs if x['M']==8 and x['method']=='Continuous joint balanced')
    dd2=next(x for x in designs if x['M']==8 and x['method']=='Reference trace 0')
    for dsg in [dd,dd2]:
        r,a,b=map(np.array,[dsg['r'],dsg['a'],dsg['b']])
        for rot in [0,5,10,20,30]:
            for span in [0,.1,.2]:
                q=channel(r,TEST)@Rotation.from_rotvec(np.array([0,np.deg2rad(rot),0])).as_matrix().T
                W=a+np.einsum('kmi,ji->kmj',q,b)
                eff=.95-span*np.arange(m)/(m-1)
                V=W*eff; V=np.concatenate([V,1-V.sum(-1,keepdims=True)],axis=-1)
                assert V.min()>-1e-12 and np.max(abs(V.sum(-1)-1))<1e-10
                e=1-np.diagonal(V[:,:,:m],axis1=1,axis2=2).mean()
                I=(V*np.log2(np.maximum(V,1e-300)/np.maximum(V.mean(1)[:,None,:],1e-300))).sum((1,2)).mean()/m
                phys.append(dict(method=dsg['method'],rotation=rot,efficiency_span=span,mean_SER_with_erasure=e,mean_MI_per_arrival_attempt=I,erasure=V[:,:,-1].mean()))
    pd.DataFrame(phys).to_csv(OUT/'physical.csv',index=False)
    # reversal of AD and depolarization only, lambda phase commutes here
    order=[]
    for dsg in [dd,dd2]:
        r,a,b=map(np.array,[dsg['r'],dsg['a'],dsg['b']])
        g,p,d=TEST.T;ss=channel(r,TEST);ss[:,:,2]+= (d*g)[:,None]
        V=a+np.einsum('kmi,ji->kmj',ss,b)
        I=(V*np.log2(np.maximum(V,1e-300)/np.maximum(V.mean(1)[:,None,:],1e-300))).sum((1,2)).mean()/m
        order.append(dict(method=dsg['method'],SER=1-np.diagonal(V,axis1=1,axis2=2).mean(),mean_MI=I,worst_symbol=np.diagonal(V,axis1=1,axis2=2).min()))
    pd.DataFrame(order).to_csv(OUT/'channel_order.csv',index=False)
    print('Completed',len(rows),'searches and',len(comparisons),'receiver comparisons',flush=True)
    (OUT/'versions.txt').write_text('Python '+platform.python_version()+'\n'+'\n'.join(x+'=='+version(x) for x in ['numpy','scipy','pandas','matplotlib'])+'\n')
if __name__=='__main__':main()
