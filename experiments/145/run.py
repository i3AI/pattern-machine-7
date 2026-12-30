from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'143/run.py'))
group,pool,split,center,patch,rule,raw=[alg[k] for k in ('group','pool','split','center','patch','rule','raw')]
wt=np.array([4,2,1]);w=np.array([16,4,1]);ids=np.array([256,16,1])
names=['online','raw','rebuild','given']
pairs=[(i,j) for i in range(3) for j in range(3) if i!=j]
def signed(M,N):
    return split(np.concatenate([a-b*(a.sum(0)/np.maximum(b.sum(0),1)) for a,b in zip(M,N)],1))
def hist(C):
    X=C-C.sum(3,keepdims=True)*(C.sum(1)/np.maximum(C.sum((1,3))[:,:,None],1))[:,None,:,:]
    return split(X.transpose(1,0,2,3).reshape(16,-1))
def rebuild(F,g,expected):
    match=(F@(2*g-1))*(2*expected-1)
    n=F.sum(1)
    return signed(*[np.array([np.bincount(16*raw[:,i]+raw[:,j],weights=z,minlength=256).reshape(16,16) for i,j in pairs]) for z in [match,n]])
def equivalent(code,t):
    return bool(np.array_equal(code[:,None]==code,t[:,None]==t))
def run(seed):
    r=np.random.default_rng(seed);z=r.permutation(np.arange(16)%4);T=np.stack([z//2,z%2]);T^=T[:,:1].copy()
    t,h=T;alias=np.array([np.where(t==b)[0] for b in range(2)])
    field=r.integers(16,size=64);frames=[field];acts=[];records=[];live=[]
    S,N=np.zeros((2,6,16,16));H=np.zeros((6,16,16,16));D=np.zeros((3,16,16));F=np.zeros((4096,16));B=np.zeros((8,16));A={k:np.zeros((64,16)) for k in names}
    def truth(q):
        y=rule(t[q])^h[q[:,0]]^h[q[:,2]]
        return y,(.15+.7*(y[:,None]==t))/8
    def predict(q):
        g=split(np.concatenate([center(c) for c in D],1))
        C=B.copy()
        for x,v,a in records:np.add.at(C,(g[x[a==0]]@wt,v[a==0]),1)
        u=group(C);zx=g[raw]@wt;labels=u[zx]
        ordinary=pool(C,u);expected=(ordinary[zx][:,g==1].sum(1)>.5).astype(int)
        second=dict(zip(names,[signed(S,N),hist(H),rebuild(F,g,expected),h]))
        codes={k:2*g+b for k,b in second.items()};codes['given']=2*t+h
        P={};U={};inputs={}
        for k,c in codes.items():
            M=A[k].copy()
            for x,v,a in records:np.add.at(M,(c[x[a==1]]@w,v[a==1]),1)
            U[k]=group(M);inputs[k]=c[q]@w;P[k]=pool(M,U[k])[inputs[k]]
            assert np.allclose(P[k].sum(1),1)
        return g,codes,P,U,inputs,ordinary[g[q]@wt]
    for _ in range(128):
        q=patch(field);act=r.integers(2,size=64);acts.append(act)
        g,codes,P,U,inp,ordinary=predict(q)
        y,dist=truth(q);active=act==1
        live.extend(np.stack([abs(v[active]-dist[active]).sum(1)/2 for v in P.values()],1))
        y[~active]=rule(t[q[~active]]);nxt=alias[y^(r.random(64)<.15),r.integers(8,size=64)]
        if len(records)==8:
            x,v,a=records.pop(0)
            np.add.at(B,(g[x[a==0]]@wt,v[a==0]),1)
            for k,M in A.items():np.add.at(M,(codes[k][x[a==1]]@w,v[a==1]),1)
        records.append((q,nxt,act))
        for M,a in zip(D,q[~active].T):np.add.at(M,(a,nxt[~active]),1)
        pred=(ordinary[:,g==1].sum(1)>.5).astype(int)
        evidence=2*(g[nxt[active]]==pred[active]).astype(int)-1
        for k,(i,j) in enumerate(pairs):
            x=q[active,i];y=q[active,j]
            np.add.at(S[k],(x,y),evidence);np.add.at(N[k],(x,y),1)
            np.add.at(H[k],(x,y,nxt[active]),1)
        np.add.at(F,(q[active]@ids,nxt[active]),1)
        field=nxt;frames.append(field)
    for k,(i,j) in enumerate(pairs):
        ref=np.zeros_like(H[k]);np.add.at(ref,(raw[:,i],raw[:,j]),F)
        assert np.array_equal(ref,H[k]) and np.array_equal(N[k],ref.sum(2))
    q=raw[F.sum(1)==0];_,dist=truth(q);g,codes,P,U,inp,ordinary=predict(q);ix=r.choice(len(q),24,replace=False)
    return dict(seed=seed,equivalent={k:equivalent(v,2*t+h) for k,v in codes.items()},classes=T,frames=frames,actions=acts,size=len(q),test=q[ix],code=codes,truth=dist[ix],ordinary=ordinary[ix],outputs={k:v[ix] for k,v in P.items()},inputs={k:v[ix] for k,v in inp.items()},labels=U,tv={k:abs(v-dist).sum(1).mean()/2 for k,v in P.items()},live=dict(zip(P,np.mean(live,0))),first=(g==t).mean(),agreement={k:max((v%2==h).mean(),(v%2!=h).mean()) for k,v in codes.items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(4700,4720)],default=lambda a:a.tolist()))
