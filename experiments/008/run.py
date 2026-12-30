"""Online selection, additive prediction, pair selection and a neural baseline."""
from pathlib import Path
from itertools import combinations,product
import json
import numpy as np

X=np.array(list(product([0,1],repeat=4)))
test=np.array([0,7,8,15])
train=np.delete(np.arange(16),test)
pairs=np.array(list(combinations(range(4),2)))
keys=np.column_stack([X,2*X[:,pairs[:,0]]+X[:,pairs[:,1]]])
cols=np.arange(10)
features=np.column_stack([2*X-1,np.ones(16)])
assert np.linalg.matrix_rank(features[train])==5
assert all(len(set(key))==4 for key in keys[train,4:].T)
names=['single','linear','pair','network']

def run(seed,reliability):
    rng=np.random.default_rng(seed)
    correct=rng.permutation(4)[:2]
    w=rng.normal(0,.3,(7,16))
    v=rng.normal(0,.2,(17,4))
    ids=rng.choice(train,4096)
    qs,coin=rng.integers(2,size=(2,4096))
    switches=rng.random(4096)>=reliability
    answers=X[ids,correct[qs^switches]]*2+coin
    counts=np.ones((2,10,4,4))
    loss=np.zeros((2,10))
    gram=np.stack([np.eye(5)]*2)
    cross=np.zeros((2,5,4))
    eye=np.eye(4)
    u=np.array([[np.r_[2*x-1,q,1-q,1.] for x in X] for q in (0,1)])
    def checkpoint(step):
        truth=[]
        forecasts=[]
        for q in [0,1]:
            prob=counts[q,cols,keys]
            prob/=prob.sum(axis=2,keepdims=True)
            lin=np.maximum(features@np.linalg.solve(gram[q],cross[q]),0)
            lin/=lin.sum(1,keepdims=True)
            logits=np.column_stack([np.maximum(u[q]@w,0),np.ones(16)])@v
            net=np.exp(logits-logits.max(1,keepdims=True))
            net/=net.sum(1,keepdims=True)
            forecasts.append(np.stack([prob[:,loss[q,:4].argmin()],lin,
                                       prob[:,4+loss[q,4:].argmin()],net]))
            a=X[:,correct[q]]
            b=X[:,correct[1-q]]
            target=np.repeat((reliability*np.eye(2)[a]+(1-reliability)*np.eye(2)[b])/2,2,axis=1)
            truth.append(target)
        err=.5*np.abs(np.array(forecasts)-np.array(truth)[:,None]).sum(-1)
        assert np.isfinite(err).all()
        same=X[:,correct[0]]==X[:,correct[1]]
        def scores(indices):
            if not len(indices): return None
            return dict(zip(names,err[:,:,indices].mean(axis=(0,2))))
        return dict(step=step,held=scores(test),all=scores(np.arange(16)),
                    agreement=scores(test[same[test]]),disagreement=scores(test[~same[test]]))
    history=[]
    for i,(x,q,y) in enumerate(zip(ids,qs,answers)):
        k=keys[x]
        groups=counts[q,cols,k]
        loss[q]-=np.log(groups[:,y]/groups.sum(1))
        counts[q,cols,k,y]+=1
        h=np.empty(17)
        h[:16]=np.maximum(u[q,x]@w,0)
        h[16]=1.
        logits=h@v
        prob=np.exp(logits-logits.max())
        grad=prob/prob.sum()-eye[y]
        lr=.05/np.sqrt(1+i/512)
        w-=lr*np.outer(u[q,x],(v[:-1]@grad)*(h[:-1]>0))
        v-=lr*np.outer(h,grad)
        gram[q]+=np.outer(features[x],features[x])
        cross[q,:,y]+=features[x]
        if i+1 in (128,512,4096):
            history.append(checkpoint(i+1))
    return dict(seed=seed,reliability=reliability,assignment=correct.tolist(),
                history=history,**history[-1]['held'])

if __name__=='__main__':
    rows=[run(seed,r) for seed in range(50,74) for r in [1.,.75,.5]]
    (Path(__file__).with_name('results.json')).write_text(json.dumps(rows,indent=2)+'\n')
