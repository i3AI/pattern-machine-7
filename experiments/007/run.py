"""Online choice among four supplied partitions, with a negative control."""
from pathlib import Path
from itertools import product
import json
import numpy as np

X=np.array(list(product([0,1],repeat=4)))
test=[0,7,8,15]
train=np.delete(np.arange(16),test)
for a in range(4):
    for b in range(a):
        assert len(set(map(tuple,X[train][:,[a,b]])))==4
cols=np.arange(4)

def ideal(x,correct):
    return np.repeat(np.eye(2)[x[correct]]/2,2,axis=1)

def run(seed,control):
    rng=np.random.default_rng(seed)
    correct=rng.permutation(4)[:2]
    w=rng.normal(0,.3,(7,16))
    v=rng.normal(0,.2,(17,4))
    ids=rng.choice(train,4096)
    questions,coin,shuffled=rng.integers(2,size=(3,4096))
    counts=np.ones((2,4,2,4))
    global_counts=np.ones((2,4))
    losses=np.zeros((2,4))
    log=np.zeros(4)
    trace=[]
    def predict(x,q):
        u=np.r_[2*x-1,q,1-q,1.]
        h=np.r_[np.maximum(u@w,0),1.]
        logits=h@v
        p=np.exp(logits-logits.max())
        p/=p.sum()
        table=counts[q,cols,x]
        table=table/table.sum(1,keepdims=True)
        probs=np.array([global_counts[q]/global_counts[q].sum(),p,
                        table[losses[q].argmin()],table[correct[q]]])
        return u,h,table,probs
    for i,idx in enumerate(ids):
        x=X[idx]
        actual=questions[i]
        q=shuffled[i] if control else actual
        y=x[correct[actual]]*2+coin[i]
        u,h,table,probs=predict(x,q)
        log-=np.log(np.maximum(1e-12,probs[:,y]))
        losses[q]-=np.log(np.maximum(1e-12,table[:,y]))
        counts[q,cols,x,y]+=1
        global_counts[q,y]+=1
        grad=probs[1].copy()
        grad[y]-=1
        lr=.05/np.sqrt(1+i/512)
        w-=lr*np.outer(u,(v[:-1]@grad)*(h[:-1]>0))
        v-=lr*np.outer(h,grad)
        if i+1 in [8,16,32,64,128,256,512,1024,2048,4096]:
            trace.append([i+1,*losses.argmin(1).tolist()])
    err=np.zeros((4,2))
    forecasts=[]
    for idx in test:
        x=X[idx]
        targets=ideal(x,correct)
        for q in [0,1]:
            target=targets.mean(0) if control else targets[q]
            probs=predict(x,q)[-1]
            err[:,q]+=np.abs(probs-target).sum(1)/2/len(test)
            forecasts.append(dict(pattern=''.join(map(str,x)),query=q,truth=target.tolist(),p=probs.tolist()))
    return dict(seed=seed,control=control,correct=correct.tolist(),chosen=losses.argmin(1).tolist(),
                trace=trace,loss=(log/4096).tolist(),errors=err.tolist(),forecasts=forecasts,
                selector=err[2].mean(),direct=err[1].mean(),unconditional=err[0].mean(),supplied=err[3].mean())

if __name__=='__main__':
    rows=[run(seed,control) for seed in range(30,50) for control in (False,True)]
    for c in [False,True]:
        a=[r for r in rows if r['control']==c]
        print(c,[(k,np.mean([r[k] for r in a])) for k in ['selector','direct','unconditional','supplied']])
        print(sum(r['chosen']==r['correct'] and max(r['errors'][2])<=.1 and r['selector']<r['unconditional'] for r in a))
    Path(__file__).with_name('results.json').write_text(json.dumps(rows,indent=2)+'\n')
