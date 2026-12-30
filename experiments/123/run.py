import numpy as np,json
from pathlib import Path
def groups(S,N):
    def centered(s,n):
        return s-n*(s.sum(0)/np.maximum(n.sum(0),1))
    M=np.column_stack([centered(S,N),centered(S.T,N.T)])
    return (np.linalg.svd(M,full_matrices=False)[0][:,0]>0).astype(int) if M.any() else np.zeros(len(S),int)
def pool(S,l,r):
    return np.bincount((2*l[:,None]+r).ravel(),weights=S.ravel(),minlength=4).reshape(2,2)
def prob(s):
    return 1/(1+np.exp(-np.clip(s*np.log(.85/.15),-500,500)))
def run(seed):
    rng=np.random.default_rng(seed);t=rng.permutation([0,1]*8)
    order=rng.permutation(16);hold=np.isin((order[None]-order[:,None])%16,rng.choice(np.arange(1,16),4,replace=False))
    a,b=np.where(hold)
    x=[int(rng.integers(16))]
    for i in range(768):x.append(int(rng.choice(np.flatnonzero(~hold[x[-1]]))))
    flip=rng.random(768)<.15
    out=dict(seed=seed,tones=t.tolist(),a=a.tolist(),b=b.tolist())
    for name,r in [('balanced',rng.choice([6,9])),('other',rng.choice([1,2,4,7,8,11,13,14]))]:
        Y=(r>>(2*t[:,None]+t))&1
        S=np.zeros((16,16));N=S.copy();live=[];checks=[]
        for i in range(769):
            g=groups(S,N);mean=S.sum()/max(N.sum(),1);A=S-N*mean
            l=(A.sum(1)>0).astype(int);h=(A.sum(0)>0).astype(int);f=((A+A.T).sum(1)>0).astype(int)
            methods=dict(profile=(g,g),frequency=(f,f),additive=(l,h),given=(t,t))
            P={k:prob(pool(S,u,v))[u[:,None],v] for k,(u,v) in methods.items()}
            P['direct']=prob(S)
            if i in [32,128,384,768]:
                checks.append(dict(time=i,truth=Y[a,b],models={k:dict(error=((p[a,b]-Y[a,b])**2).mean(),outputs=p[a,b],codes=methods.get(k,None),agreement=[max((u==t).mean(),(u!=t).mean()) for u in methods.get(k,())]) for k,p in P.items()}))
            if i==768:break
            u,v=x[i:i+2];assert not hold[u,v]
            live.append([(p[u,v]-Y[u,v])**2 for p in P.values()])
            S[u,v]+=2*(Y[u,v]^flip[i])-1;N[u,v]+=1
        assert N.sum()==768 and not N[hold].any()
        out[name]=dict(rule=int(r),checks=checks,stream=dict(zip(P,np.mean(live,0))),final={k:m['error'] for k,m in checks[-1]['models'].items()})
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2500,2520)],default=lambda a:a.tolist()))
