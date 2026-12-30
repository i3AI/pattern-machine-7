from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
identity=runpy.run_path(str(here.parent/'190/run.py'))['identity']
def env(h):
    x=np.arange(32);P=np.ones((32,2,32))*.5
    for b in range(2):
        diff=(x[None,:]//8-x[:,None]//8)%4
        P[:,b]*=np.where(diff==(1 if b==0 else 3),.9,np.where(diff%2,.1,0))
        for bit,rate in [(4,.1),(2,.3)]:
            same=((x[:,None]^x[None,:])&bit)==(bit*b)
            P[:,b]*=.5+np.where(same,1,-1)*.5*(1-2*rate)**h
    assert np.allclose(P.sum(-1),1)
    return P
def maps(Ts):
    out=[];m=np.arange(32)
    for A in Ts:
        H=np.eye(m.max()+1)[m];T=np.stack([H.T@t@H for t in A.transpose(1,0,2)],1)
        m=identity(T/np.maximum(1e-12,T.sum(-1,keepdims=True)))[m];out.append(m)
    return out
def run(seed):
    r=np.random.default_rng(seed);x=np.arange(32);N=8192;u=r.integers(2,size=N);z=np.empty(N+1,int);z[0]=r.integers(32)
    d=(z[0]//8+np.cumsum((1-2*u)*np.where(r.random(N)<.9,1,-1)))%4
    y=np.zeros((3,N),int);hs=[1,4,16]
    for bit,p in [(4,.1),(2,.3)]:
        f=(r.random((16,N))<p).astype(int);f[0]^=u
        start=np.r_[int(z[0]//bit%2),np.cumsum(f.sum(0))[:-1]+int(z[0]//bit%2)]
        y+=bit*((start+np.cumsum(f,axis=0)[[0,3,15]])%2)
    y+=8*d+r.integers(2,size=(3,N));z[1:]=y[2]
    goal=np.column_stack([r.integers(2,size=(32,64)),np.eye(16)[x//2],x//4%2,x//2%2])
    true=[env(h) for h in hs];exact=maps(true)
    demo=[0,64,80,81]
    out=dict(seed=seed,goals=goal[:,demo],exact=[int(m.max()+1) for m in exact],budgets=[])
    for n in [N]:
        Ts=[]
        for v in y:
            T=np.zeros((32,2,32));np.add.at(T,(z[:n],u[:n],v[:n]),1);Ts.append(T)
        serial=maps(Ts);direct=[maps([T])[0] for T in Ts];stages=[]
        m=serial[0];H=np.eye(m.max()+1)[m];I=np.eye(32)
        def norm(t):return t/np.maximum(1,t.sum(-1,keepdims=True))
        def proj(l,a,r):return norm(np.stack([l.T@t@r for t in a.transpose(1,0,2)],1))
        jump=identity(proj(H,Ts[2],H))[m]
        starts=identity(proj(H,Ts[2],I))[m];ends=identity(proj(I,Ts[2],H))
        passive=norm(H[y[1]].T@H[y[2]])
        compose=identity(proj(H,Ts[1],H)@passive)[m]
        for j,(P,A) in enumerate(zip(true,Ts)):
            if j!=2:continue
            opt=P@goal;stage=dict(delay=hs[j],optimal=opt[:,:,demo],models={})
            for k,m in dict(serial=serial[j],direct=direct[j],raw=x,jump=jump,starts=starts,ends=ends,compose=compose,exact=exact[j]).items():
                H=np.eye(m.max()+1)[m];B=np.stack([H.T@t for t in (P if k=='exact' else A).transpose(1,0,2)],1)
                F=B/np.maximum(B.sum(-1,keepdims=True),1e-12)
                q=F@goal;pi=q[m].argmax(1);reg=(opt.max(1)-np.where(pi,opt[:,1],opt[:,0])).mean(0)
                target=x//[2,4,8][j]
                stage['models'][k]=dict(n=len(B),correct=bool(np.array_equal(m[:,None]==m[None,:],target[:,None]==target[None,:])),actions=2*len(B),tv=abs(F[m]-P).sum(-1).mean()/2,regret=reg.mean(),single=reg[64:80].mean(),fast=reg[-1],mid=reg[-2],mapping=m,q=q[:,:,demo],forecast=F)
            stages.append(stage)
        out['budgets'].append(stages)
    out['models']=out['budgets'][0][0]['models'];return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10100,10120)],default=lambda x:x.tolist(),allow_nan=False))
