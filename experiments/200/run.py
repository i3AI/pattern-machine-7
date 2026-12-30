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
    start=z[:-1];mask=u==0;fit=mask&(np.arange(N)<6144);test=mask&~fit
    risk=((x//8==0)&(x//2%2==1)).astype(int);draw=r.random(N)
    out=dict(seed=seed,models={},null={},example=dict(start=start[:16],button=u[:16],final=y[2,:16]))
    for null in [False,True]:
        p=np.where((risk==1)&(not null),.08,.002);light=(draw<p[start])&mask
        if not null:out['example']['light']=light[:16]
        def estimate(g,sel):
            c=np.bincount(g[start[sel]],minlength=g.max()+1)
            w=np.bincount(g[start[sel]],weights=light[sel],minlength=len(c))
            return np.where(c>0,w/np.maximum(1,c),.5)
        def split(validate):
            use=fit if validate else mask
            s=estimate(m,use)[m]>.04
            def encode():return np.unique(2*compose+s,return_inverse=True)[1]
            if validate:
                g=encode();coarse=estimate(compose,use)[compose];fine=estimate(g,use)[g]
                delta=(light-coarse[start])**2-(light-fine[start])**2
                benefit=np.bincount(compose[start[test]],weights=delta[test],minlength=compose.max()+1)
                s=s&(benefit[compose]>0)
            return encode()
        for k,g in dict(compose=compose,first=m,raw=x,switch=split(False),check=split(True),given=risk if not null else np.zeros_like(risk)).items():
            rates=estimate(g,mask);pred=rates[g];A=pred<=.04
            out['null' if null else 'models'][k]=dict(n=len(rates),actions=2*len(rates),regret=(np.maximum(.04-p,0)-A*(.04-p)).mean(),hazard=A[risk==1].mean(),ordinary=(~A[risk==0]).mean(),error=((pred-p)**2).mean(),mapping=g,rates=rates)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10200,10220)],default=lambda x:x.tolist(),allow_nan=False))
