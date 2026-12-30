from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'128/run.py'))
group,calc=[alg[k] for k in ('group','calc')]
def freq(C):
    return (C+.5)/(C.sum(1,keepdims=True)+C.shape[1]*.5)
def pool(C,g):
    m=np.zeros((2,C.shape[1]));np.add.at(m,g,C)
    return freq(m)[g]
def split(M):
    w=np.linalg.eigh(M@M.T)[1][:,-1]
    g=(w>0).astype(int)
    return g^g[0] if M.any() else np.zeros(len(g),int)
def center(C):
    return C-C.sum(1,keepdims=True)*C.sum(0)/max(C.sum(),1)
def world(seed,n):
    r=np.random.default_rng([seed,n]);t=r.permutation(np.arange(n)%2);t=t^t[0]
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    keys=list(r.integers(n,size=3));D=np.zeros((4,n,n));U,V,G=np.zeros((3,8,n));s=h=0
    weights=np.array([4,2,1]);powers=np.array([n*n,n,1])
    def codes(d):
        return split(np.concatenate([center(C) for C in d],1))
    for i in range(2048):
        g=codes(D);q=codes(D[2:3]);x=keys[-1];s=(2*s+g[x])%8;h=(2*h+q[x])%8
        z=t[keys[-3:]]@weights;v=alias[calc(z,False)^(r.random()<.15),r.integers(n//2)]
        for j in range(min(4,len(keys))):D[j,keys[-1-j],v]+=1
        U[s,v]+=1;V[h,v]+=1;G[z,v]+=1;keys.append(v)
    g=codes(D);q=codes(D[2:3]);seq=np.lib.stride_tricks.sliding_window_view(np.array(keys),4)
    hist,inv=np.unique(seq[:,:3]@powers,return_inverse=True);F=np.zeros((len(hist),n));np.add.at(F,(inv,seq[:,3]),1)
    def profile(j):
        _,ix=np.unique(np.delete(seq,j,axis=1)@powers,return_inverse=True)
        M=np.zeros((n,ix.max()+1));np.add.at(M,(seq[:,j],ix),1)
        return center(M)
    sub=split(np.concatenate([profile(j) for j in range(4)],1))
    X=np.indices((n,n,n)).reshape(3,-1).T;ids=np.flatnonzero(~np.isin(np.arange(n**3),hist)&np.isin(X,np.unique(keys)).all(1))
    test=X[r.choice(ids,min(len(ids),2048),replace=False)]
    Y=calc(t[test]@weights,False)
    truth=(.15+.7*(Y[:,None]==t))*2/n
    def refit(c):
        M=np.zeros((8,n));np.add.at(M,(c[seq[:,:3]]@weights,seq[:,3]),1);return M
    assert np.array_equal(refit(t),G)
    methods=dict(repeat=(g,U,1),counts=(g,U,0),simple=(q,V,0),given=(t,G,1),givenCounts=(t,G,0),recode=(g,refit(g),1),substitute=(sub,refit(sub),1))
    out=dict(n=n,seen=len(hist),size=len(test),classes=t,test=test[:16],truth=truth[:16],models={})
    def score(k,p,idx,**kw):
        assert np.allclose(p.sum(1),1) and np.allclose(truth.sum(1),1) and np.min(p)>=0
        avg=np.zeros_like(truth)
        for b in np.unique(idx):avg[idx==b]=truth[idx==b].mean(0)
        out['models'][k]=dict(tv=abs(p-truth).sum(1).mean()/2,floor=abs(avg-truth).sum(1).mean()/2,outputs=p[:16],labels=idx[:16],**kw)
    for k,(c,C,use) in methods.items():
        inputs=c[test]@weights;u=group(C) if use else np.arange(8)
        score(k,(pool(C,u) if use else freq(C))[inputs],u[inputs],code=c,agreement=max((c==t).mean(),(c!=t).mean()),inputs=inputs[:16])
    M=center(F);axis=np.linalg.eigh(M.T@M)[1][:,-1];labels=(M@axis>0).astype(int)
    labels^=int(labels[0]) if hist[0]==0 else 0
    # If raw history zero is observed and names reverse, unobserved ties still follow the protocol's group zero.
    for k,C in [('direct',F[labels==0].sum(0)),('pooled',F.sum(0))]:
        p=(C+.5)/(C.sum()+n*.5)
        score(k,np.broadcast_to(p,truth.shape),np.zeros(len(test),int))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,small=world(i,16),large=world(i,32)) for i in range(3400,3420)],default=lambda a:a.tolist()))
