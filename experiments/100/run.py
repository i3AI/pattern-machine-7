from pathlib import Path
import numpy as np,json
def group(x,k,prior=None):
    v=x.T-x.mean(0)[:,None]
    v/=np.maximum(1e-10,np.linalg.norm(v,axis=1,keepdims=True))
    d=((v[:,None]-v[None,:])**2).sum(2)
    if prior is not None:
        w=(prior[:,None]==np.arange(12)).astype(float)
        w/=w.sum(0)
        d=w.T@d@w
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
    def repeat(g,x=x):
        pooled=np.stack([x[:,g==j].mean(1) for j in range(12)],1)
        return group(pooled,3)[g]
    initial=repeat(lower);rnd=r.permutation(48)//4
    order=r.permutation(48);cal=r.choice(order[:24],24);test=order[24:]
    y=sense(same(big)[cal]);valid=test[:,None]!=np.arange(48);train=cal[:,None]!=np.arange(48)
    rel=same(initial)[cal]
    def rate(mask):return (y[mask].sum()+.5)/(mask.sum()+1)
    hi,lo=rate(train&rel),rate(train&~rel)
    regroup=r.permutation(12)//4;new=r.permutation(48)//4
    source=r.integers(48,size=192);small=r.random((192,1))<.75
    noise=r.random((192,48));probe=r.random((24,24,48))
    out=dict(seed=seed,parts=lower.tolist(),source=int(test[0]),high=hi,low=lo)
    for case,p,b in [('stable',part,regroup[part]),('broken',new,new//4)]:
        window=x[-48:].copy();steps=[]
        for t in range(0,192,8):
            if t==96:p,b=part,big
            truth=.1+.8*same(b)[test];obs=probe[t//8]<truth
            groups=dict(repeat=repeat(lower,window),direct=group(window,3),constrained=group(window,3,lower)[lower],frozen=initial,random=repeat(rnd,window),given=b)
            models={}
            for name,g in groups.items():
                pred=np.where(same(g)[test],hi,lo)
                models[name]=dict(error=((pred-truth)**2)[valid].mean(),loss=-np.log2(np.where(obs,pred,1-pred)[valid]).mean(),outputs=pred[0].round(6).tolist())
            steps.append(dict(t=t,models=models,truth=truth[0].tolist(),obs=obs[0].astype(int).tolist(),last=window[-1].astype(int).tolist()))
            sl=slice(t,t+8)
            a=np.where(small[sl],same(p)[source[sl]],same(b)[source[sl]])
            window=np.vstack([window[8:],(noise[sl]<(.1+.8*a)).astype(float)])
        out[case]=dict(steps=steps)
        for h,key in enumerate(['early','late','back','end']):
            out[case][key]={k:{f:float(np.mean([s['models'][k][f] for s in steps[h*6:h*6+6]])) for f in ['error','loss']} for k in models}
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1960,1980)]))
