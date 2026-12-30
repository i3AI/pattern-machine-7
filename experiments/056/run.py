import numpy as np,json
from pathlib import Path
def split(X):return (np.linalg.svd(X,full_matrices=False)[2][0]>=0).astype(int)
def run(seed):
    rng=np.random.default_rng(seed)
    hidden=rng.permutation(np.arange(32)%2)
    classes=np.stack([np.flatnonzero(hidden==j) for j in range(2)])
    base=rng.permutation(np.arange(32)%2)
    rank=rng.integers(16,size=(32,32))
    a=np.array([rng.permutation(np.arange(32)%2) for _ in range(32)])
    order=rng.permutation(1024)
    test=rng.integers(2,size=128)
    start=classes[test,rng.integers(16,size=128)]
    given=classes[np.arange(2),rng.integers(16,size=2)]
    labels=hidden.copy()^int(rng.integers(2))
    eq=(hidden[:,None]==hidden)[np.triu_indices(32,1)]
    out=dict(seed=seed,hidden=hidden.tolist(),given=given.tolist(),labels=labels.tolist(),start=start[:4].tolist())
    for name,act,change in [('switch',a,1),('inert',a,0),('passive',0*a,1),('passiveInert',0*a,0)]:
        obs=classes[base[:,None]^(act*change),rank]
        count=np.zeros((32,2,32))
        pre=0.
        for k in order:
            i,j=divmod(k,32)
            row=count[i,act[i,j]]
            prob=(row+.5)/(row.sum()+16)
            pre+=(prob@prob+1-2*prob[obs[i,j]])/2
            row[obs[i,j]]+=1
        freq=count/np.maximum(1,count.sum(2,keepdims=True))
        diff=freq[:,1]-freq[:,0] if act.any() else np.zeros((32,32))
        codes=dict(contrast=split(diff) if act.any() else np.zeros(32,int),
            passive=split(freq[:,0]-1/32),marginal=(diff.sum(0)>=0).astype(int),oracle=hidden)
        truth=(hidden[None,:]==(test^change)[:,None])/16
        stats={}
        for key in [*codes,'raw','uniform']:
            p=np.full_like(truth,1/32,dtype=float)
            data={}
            if key in codes:
                code=codes[key]
                read=np.full((2,2),.5)
                if act.any() and len(np.unique(code))==2:
                    np.add.at(read,(code[obs[act==0]],code[obs[act==1]]),1)
                    read/=read.sum(1,keepdims=True)
                    p=read[code[start,None],code[None,:]]/np.bincount(code)[None,code]
                matches=code[:,None]==code[given]
                forecast=np.where(matches.sum(1)==1,labels[given][matches.argmax(1)],.5)
                data=dict(code=code.tolist(),read=read.tolist(),
                    agreement=((code[:,None]==code)[np.triu_indices(32,1)]==eq).mean(),
                    transfer=(1-abs(forecast-labels))[~np.isin(np.arange(32),given)].mean(),label=forecast.tolist())
            elif key=='raw':
                v=count[:,1].sum(0)+.5
                p[:]=v/v.sum()
            assert np.allclose(p.sum(1),1)
            stats[key]=dict(**data,distance=abs(p-truth).sum(1).mean()/2,mass=(p*(truth>0)).sum(1).mean(),examples=p[:4].round(6).tolist())
        out[name]=dict(models=stats,online=pre/1024,truth=truth[:4].tolist())
    assert out['passive']['models']==out['passiveInert']['models']
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1080,1100)]))
