from pathlib import Path
import numpy as np,json,itertools
here=Path(__file__).resolve().parent
def cluster(x,n):
    ids=grouping((x+.5)/5,n);size=np.bincount(ids)
    total=np.zeros((n,x.shape[1]));np.add.at(total,ids,x)
    return (total+.5)/(4*size[:,None]+1),size/len(x)
def grouping(a,n):
    idx=np.arange(len(a));size=np.ones(len(a))
    while len(a)>n:
        d=((a[:,None]-a[None,:])**2).sum(2)
        d[np.tril_indices(len(a))]=np.inf
        i,j=np.unravel_index(d.argmin(),d.shape)
        a[i]=(a[i]*size[i]+a[j]*size[j])/(size[i]+size[j])
        size[i]+=size[j];idx[idx==j]=i;idx[idx>j]-=1
        a=np.delete(a,j,0);size=np.delete(size,j)
    return idx
def parts(train,code):
    return [(np.flatnonzero(code==i),*cluster(train[:,code==i],4)[:2]) for i in np.unique(code)]
def forecast(models,obs,mask):
    out=np.zeros(mask.shape)
    for ix,p,prior in models:
        w=np.tile(prior,(len(mask),1))
        for j,k in enumerate(ix):
            w*=np.where(mask[:,k,None],np.where(obs[:,k,None],p[:,j],1-p[:,j]),1)
        out[:,ix]=(w/w.sum(1,keepdims=True))@p
    return out
def direct(r,obs,mask):
    a=r.mean(0);joint=r.T@r/len(r)
    on=joint/a[:,None];off=(a[None,:]-joint)/(1-a[:,None])
    h=np.log(a/(1-a))+(obs&mask)@np.log(on/off).T+((~obs)&mask)@np.log((1-on)/(1-off)).T
    return 1/(1+np.exp(-h))
def merge(v,true,average):
    groups=[[i] for i in range(len(v))];first=None
    full=((v[:,None]-v[None,:])**2).sum(2)
    while len(groups)>3:
        means=np.array([v[g].mean(0) for g in groups])
        variance=np.array([v[g].var(0).sum() for g in groups])
        d=((means[:,None]-means[None,:])**2).sum(2)
        d[np.tril_indices(len(groups))]=np.inf
        a=d+variance[:,None]+variance[None,:]
        i,j=np.unravel_index((a if average else d).argmin(),a.shape)
        assert abs(a[i,j]-full[np.ix_(groups[i],groups[j])].mean())<1e-10
        if first is None and true[groups[i][0]]!=true[groups[j][0]]:
            label=np.array([true[g[0]] for g in groups])
            best=np.where(label[:,None]==label[None,:],a,np.inf).min()
            first=dict(step=19-len(groups),left=groups[i].copy(),right=groups[j].copy(),centroid=float(d[i,j]),average=float(a[i,j]),correct=float(best),avoided=bool(best<a[i,j]))
        groups[i].extend(groups.pop(j))
    code=np.zeros(len(v),int)
    for j,g in enumerate(groups):code[g]=j
    return code,first
def run(seed):
    rng=np.random.default_rng(seed);tables=[]
    for _ in range(3):
        while True:
            z=rng.integers(2,size=(4,6))
            if (np.ptp(z,axis=0)>0).all() and min((u!=v).sum() for u,v in itertools.combinations(z,2))>=2:break
        tables.append(.1+.8*z)
    perm=rng.permutation(18);true=perm//6
    def prob(c):return np.concatenate([t[c[:,i]] for i,t in enumerate(tables)],1)[:,perm]
    combos=np.array(list(itertools.product(range(4),repeat=3)))
    hold=(combos[:,0]+combos[:,1])%4==combos[:,2]
    allowed=combos[~hold]
    pairs=[]
    for h in range(3):
        eligible=[(i,j) for i,j in itertools.combinations(range(len(allowed)),2) if np.array_equal(allowed[i]!=allowed[j],np.arange(3)==h)]
        pairs.extend(np.array(eligible)[rng.choice(len(eligible),24,replace=False)])
    pairs=np.array(pairs);rng.shuffle(pairs);flip=rng.random(len(pairs))<.5;pairs[flip]=pairs[flip,::-1]
    assert ((allowed[pairs[:,0]]!=allowed[pairs[:,1]]).sum(1)==1).all()
    train=rng.binomial(4,prob(allowed[pairs.ravel()]))
    r=(train+.5)/5
    def change(after):
        v=np.abs(r[::2]-after).T
        v-=v.mean(1,keepdims=True)
        return v/np.maximum(1e-10,np.linalg.norm(v,axis=1,keepdims=True))
    vec=change(r[1::2])
    learn,first=merge(vec,true,True);cent,err=merge(vec,true,False)
    assert np.array_equal(cent,grouping(vec.copy(),3))
    shuf,_=merge(change(rng.permutation(r[1::2])),true,True)
    def mismatch(g):return int(np.triu((g[:,None]==g)!=(true[:,None]==true),1).sum())
    wrong=mismatch(learn)
    models=dict(learned=parts(train,learn),given=parts(train,true),shuffled=parts(train,shuf),centroid=parts(train,cent),
        retrieval=[(np.arange(18),r,np.ones(144)/144)],whole=[(np.arange(18),*cluster(train,48)[:2])])
    out=dict(seed=seed,coverage=len(np.unique(pairs)),before=train[:8:2].tolist(),after=train[1:8:2].tolist(),shuffled=shuf.tolist(),centroid=cent.tolist(),centWrong=mismatch(cent),first=first,mistake=err,shuffleWrong=mismatch(shuf),wrong=wrong,learned=learn.tolist(),true=true.tolist())
    for case in ['held','seen','scramble']:
        pool=combos[~hold if case=='seen' else hold]
        truth=prob(pool[rng.integers(len(pool),size=512)])
        if case=='scramble':truth=np.stack([rng.permutation(v) for v in truth.T],1)
        obs=rng.random(truth.shape)<truth;mask=rng.random(truth.shape).argsort(1)<6
        predictions={k:forecast(v,obs,mask) for k,v in models.items()}
        predictions.update(pair=direct(r,obs,mask),marginal=np.tile(r.mean(0),(512,1)))
        stats={}
        for name,p in predictions.items():
            choice=np.where(mask,-1,p).argmax(1);ix=np.arange(512)
            assert not mask[ix,choice].any()
            stats[name]=dict(error=((truth-p)[~mask]**2).mean(),loss=-np.log2(np.where(obs,p,1-p)[~mask]).mean(),
              success=truth[ix,choice].mean(),real=obs[ix,choice].mean(),outputs=p[:6].round(5).tolist(),choice=choice[:6].tolist())
        out[case]=dict(truth=truth[:6].tolist(),outputs=obs[:6].astype(int).tolist(),mask=mask[:6].astype(int).tolist(),models=stats)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(1920,1940)]))
