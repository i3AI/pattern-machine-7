"""Pair interactions with marginally balanced held-out displays."""
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np

X=np.array(list(product([0,1],repeat=6)))
train=np.flatnonzero(X.sum(1)%2==0)
test=np.flatnonzero(X.sum(1)%2==1)
for subset in (train,test):
    for j in range(6):
        assert len(np.unique(np.delete(X[subset],j,axis=1),axis=0))==32
pairs=np.array(list(combinations(range(6),2)))
keys=np.column_stack([X,2*X[:,pairs[:,0]]+X[:,pairs[:,1]]])
cols=np.arange(21)
signs=2*X-1
F=np.column_stack([np.ones(64),signs,signs[:,pairs[:,0]]*signs[:,pairs[:,1]]])
assert np.array_equal(F[train].T@F[train],32*np.eye(22))
NAMES=['single','pair','linear','products','network']

def run(seed,task):
    rng=np.random.default_rng(seed)
    correct=rng.permutation(6)[:4].reshape(2,2)
    w=rng.normal(0,.3,(9,16))
    v=rng.normal(0,.2,(17,4))
    ids=rng.choice(train,4096)
    qs,coin=rng.integers(2,size=(2,4096))
    active=X[:,correct[:,0]].T.copy()
    if task=='relationship':
        active ^= X[:,correct[:,1]].T
    answers=active[qs,ids]*2+coin
    counts=np.ones((2,21,4,4))
    loss=np.zeros((2,21))
    gram=np.stack([np.eye(22)]*2)
    cross=np.zeros((2,22,4))
    eye=np.eye(4)
    u=np.array([[np.r_[2*x-1,q,1-q,1.] for x in X] for q in (0,1)])
    examples=[]
    def checkpoint(step):
        errors=[]
        selected=[]
        for q in [0,1]:
            prob=counts[q,cols,keys[test]]
            prob/=prob.sum(axis=2,keepdims=True)
            chosen=loss[q,6:].argmin()
            selected.append(pairs[chosen].tolist())
            preds=[prob[:,loss[q,:6].argmin()],prob[:,6+chosen]]
            for d in [7,22]:
                scores=np.maximum(F[test,:d]@np.linalg.solve(gram[q,:d,:d],cross[q,:d]),0)
                preds.append(scores/scores.sum(1,keepdims=True))
            logits=np.column_stack([np.maximum(u[q,test]@w,0),np.ones(len(test))])@v
            net=np.exp(logits-logits.max(1,keepdims=True))
            preds.append(net/net.sum(1,keepdims=True))
            target=np.repeat(np.eye(2)[active[q,test]]/2,2,axis=1)
            preds=np.stack(preds)
            assert np.allclose(preds.sum(2),1)
            errors.append(.5*np.abs(preds-target).sum(2).mean(1))
            if step==4096:
                for j,idx in enumerate(test):
                    examples.append(dict(query=q,pattern=''.join(map(str,X[idx])),
                                         truth=target[j].tolist(),p=preds[:,j].tolist()))
        return dict(step=step,chosen=selected,found=bool(np.array_equal(np.sort(correct),selected)),
                    **dict(zip(NAMES,np.mean(errors,axis=0))))
    history=[]
    for i,(x,q,y) in enumerate(zip(ids,qs,answers)):
        k=keys[x]
        c=counts[q,cols,k]
        loss[q]-=np.log(c[:,y]/c.sum(1))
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
        gram[q]+=np.outer(F[x],F[x])
        cross[q,:,y]+=F[x]
        if i+1 in (128,512,4096):
            history.append(checkpoint(i+1))
    return dict(seed=seed,task=task,assignment=correct.tolist(),examples=examples,
                history=history,**history[-1])

if __name__=='__main__':
    rows=[run(seed,task) for seed in range(80,100) for task in ('single','relationship')]
    (Path(__file__).with_name('results.json')).write_text(json.dumps(rows,indent=2)+'\n')
