import numpy as np,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'132/run.py'))
group,pool,freq,split,center=[alg[k] for k in ('group','pool','freq','split','center')]
def triple(x):
    return np.stack([np.roll(x,1),x,np.roll(x,-1)],1)
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation(np.arange(16)%2);t=t^t[0]
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    x=r.integers(16,size=64);frames=[x];X=[];Y=[];wt=np.array([4,2,1]);w=np.array([256,16,1])
    D=np.zeros((3,16,16));S=np.zeros((2,16,16));B=np.zeros((3,8,16));F=np.zeros((4096,16));live=[];examples=[]
    def truth(q):
        a,b,c=t[q].T;y=a^(b&c)
        return y,(.15+.7*(y[:,None]==t))/8
    def maps():
        return [split(np.concatenate([center(m) for m in A],1)) for A in [D,S]]+[t]
    def predict(q,gs):
        out={};labels={};pairs={}
        for j,(k,g) in enumerate(zip(['repeat','static','given'],gs)):
            C=B[j].copy()
            for a,b in zip(X[-8:],Y[-8:]):np.add.at(C,(g[a]@wt,b),1)
            assert C.sum()==len(X)*64
            u=group(C);z=g[q]@wt
            out[k]=pool(C,u)[z];labels[k]=u;pairs[k]=z
            if j==0:
                out['counts']=freq(C)[z]
                H=np.column_stack((np.ones(8),np.indices((2,2,2)).reshape(3,-1).T))
                beta=np.linalg.pinv(H.T@(C.sum(1)[:,None]*H))@(H.T@C)
                p=np.maximum(H[z]@beta,0);empty=p.sum(1)==0;p[empty]=1
                out['additive']=p/p.sum(1,keepdims=True)
        A=F[q@w].copy();A[A.sum(1)==0]=F.sum(0);out['direct']=freq(A)
        for p in out.values():assert np.allclose(p.sum(1),1) and p.min()>=0
        return out,labels,pairs
    for i in range(64):
        q=triple(x);g=maps();p,l,z=predict(q,g)
        y,dist=truth(q);v=alias[y^(r.random(64)<.15),r.integers(8,size=64)]
        live.append([abs(h-dist).sum(1).mean()/2 for h in p.values()])
        if i in [0,7,31,63]:examples.append(dict(step=i,outputs=p,code=g,labels=l,inputs=z,truth=dist))
        if i>=8:
            for C,m in zip(B,g):np.add.at(C,(m[X[-8]]@wt,Y[-8]),1)
        for C,a in zip(D,q.T):np.add.at(C,(a,v),1)
        for C,a in zip(S,q.T[::2]):np.add.at(C,(x,a),1)
        np.add.at(F,(q@w,v),1)
        X.append(q);Y.append(v);frames.append(v);x=v
    ids=np.flatnonzero(F.sum(1)==0);q=np.indices((16,16,16)).reshape(3,-1).T[ids]
    gs=maps();p,l,z=predict(q,gs);y,dist=truth(q);ix=r.choice(len(q),32,replace=False)
    return dict(seed=seed,classes=t,frames=frames,examples=examples,size=len(q),test=q[ix],inputs={k:v[ix] for k,v in z.items()},labels=l,code=gs,truth=dist[ix],outputs={k:v[ix] for k,v in p.items()},tv={k:abs(v-dist).sum(1).mean()/2 for k,v in p.items()},live=dict(zip(p,np.mean(live,0))),agreement=[max((g==t).mean(),(g!=t).mean()) for g in gs])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3600,3620)],default=lambda a:a.tolist()))
