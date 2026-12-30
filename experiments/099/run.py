from pathlib import Path
import numpy as np,json
def group(x,k):
    v=x.T-x.mean(0)[:,None]
    v/=np.maximum(1e-10,np.linalg.norm(v,axis=1,keepdims=True))
    d=((v[:,None]-v[None,:])**2).sum(2)
    np.fill_diagonal(d,np.inf)
    ids=np.arange(len(v));size=np.ones(len(v))
    while len(d)>k:
        i,j=sorted(np.unravel_index(d.argmin(),d.shape))
        ids[ids==j]=i;ids[ids>j]-=1
        d[i]=d[:,i]=(size[i]*d[i]+size[j]*d[j])/(size[i]+size[j])
        size[i]+=size[j];size=np.delete(size,j)
        d=np.delete(np.delete(d,j,0),j,1)
    return ids
def same(g):return g[:,None]==g
def run(seed):
    r=np.random.default_rng(seed)
    part=r.permutation(48)//4;big=part//4
    def sense(a):return (r.random(a.shape)<(.1+.8*a)).astype(float)
    sources=r.integers(48,size=240)
    x=sense(np.where(r.random((240,1))<.75,same(part)[sources],same(big)[sources]))
    lower=group(x,12)
    def repeat(g):
        pooled=np.stack([x[:,g==j].mean(1) for j in range(12)],1)
        return group(pooled,3)[g]
    groups=dict(repeat=repeat(lower),direct=group(x,3),lower=lower,random=repeat(r.permutation(48)//4),given=big)
    assert all(len(set(groups['direct'][lower==i]))==1 for i in range(12))
    order=r.permutation(48);cal=r.choice(order[:24],24);test=np.tile(order[24:],20)
    assert not set(cal)&set(test)
    y=sense(same(big)[cal]);truth=.1+.8*same(big)[test];obs=sense(same(big)[test])
    valid=test[:,None]!=np.arange(48);train=cal[:,None]!=np.arange(48)
    stats={};idx=np.arange(len(test))
    def score(name,p,g=None):
        c=np.where(valid,p,-1).argmax(1)
        assert valid[idx,c].all()
        stats[name]=dict(error=((p-truth)**2)[valid].mean(),loss=-np.log2(np.where(obs,p,1-p)[valid]).mean(),hit=truth[idx,c].mean(),actual=obs[idx,c].mean(),outputs=p[:6].round(6).tolist(),choice=c[:6].tolist(),groups=None if g is None else g.tolist(),exact=None if g is None else bool(np.array_equal(same(g),same(part if name=='lower' else big))))
    for name,g in groups.items():
        rel=same(g)
        def rate(mask):return (y[mask].sum()+.5)/(mask.sum()+1)
        score(name,np.where(rel[test],rate(train&rel[cal]),rate(train&~rel[cal])),g)
    # Include calibration readings in conditional counts, with source treated as active.
    active=np.vstack([x,np.eye(48)[cal]])
    score('pair',((active.T@np.vstack([x,y])+.5)/(active.sum(0)[:,None]+1))[test])
    return dict(seed=seed,source=test[:6].tolist(),truth=truth[:6].tolist(),obs=obs[:6].astype(int).tolist(),sample=x[:3].astype(int).tolist(),models=stats)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1940,1960)]))
