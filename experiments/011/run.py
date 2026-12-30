"""Two-stage predictive transfer with an unrelated-task control."""
from pathlib import Path
from itertools import product
import json
import numpy as np
X=np.array(list(product([-1.,1.],repeat=10)))

names=['raw','random','hidden','forecasts','truth']
checkpoints=[64,256,1024,4096,5120,8192]

def init(rng,d,o):
    return [rng.normal(0,np.sqrt(2/d),(d,32)),np.zeros(32),
            rng.normal(0,1/np.sqrt(32),(32,o)),np.zeros(o)]

def forward(p,x):
    h=np.maximum(x@p[0]+p[1],0)
    return h,1/(1+np.exp(-np.clip(h@p[2]+p[3],-60,60)))

def learn(p,x,y,ids,points,te):
    m,v=[[np.zeros_like(a) for a in p] for _ in range(2)]
    history=[]
    for step,idx in enumerate(ids.reshape(-1,16),1):
        h,prob=forward(p,x[idx])
        de=(prob-y[idx])/prob.size
        dh=(de@p[2].T)*(h>0)
        for j,g in enumerate([x[idx].T@dh,dh.sum(0),h.T@de,de.sum(0)]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if step*16 in points:
            pred=forward(p,x[te])[1]
            history.append(dict(n=step*16,acc=((pred>=.5)==y[te]).mean(),error=np.abs(pred-y[te]).mean(),
                                example=pred[:8].tolist()))
    return history

def run(seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(10)
    gates=(X[:,perm[:8:2]]!=X[:,perm[1:8:2]]).astype(float)
    split=(X[:,perm[::2]]>0).sum(1)%2
    train,test=np.flatnonzero(split==0),np.flatnonzero(split==1)
    labels=np.column_stack([gates,X[:,perm[8]]!=X[:,perm[9]]])
    for subset in (train,test):
        _,counts=np.unique(labels[subset],axis=0,return_counts=True)
        assert len(counts)==32 and (counts==16).all()
    src=rng.choice(train,4096)
    ids=rng.choice(train,8192)
    p=init(rng,10,4)
    random=forward(p,X)[0]
    source=learn(p,X,gates,src,[4096],test)[0]
    hidden,prob=forward(p,X)
    representations=[]
    demo={}
    for name,f in zip(names,[X,random,hidden,prob,gates]):
        mu=f[src].mean(0)
        sd=np.maximum(f[src].std(0),1e-6)
        xx=np.pad((f-mu)/sd,((0,0),(0,32-f.shape[1])))
        assert np.isfinite(xx).all()
        representations.append(xx)
        demo[name]=dict(values=f[test[:8]].tolist(),mu=mu.tolist(),scale=sd.tolist())
    weights=init(rng,32,1)
    rows=[]
    for task,target in [('gates',gates[:,0]!=gates[:,1]),('distractors',X[:,perm[8]]!=X[:,perm[9]])]:
        history={}
        assert target[test].mean()==.5
        for name,feat in zip(names,representations):
            history[name]=learn([w.copy() for w in weights],feat,target[:,None],ids,checkpoints,test)
        if task=='distractors':
            assert all(h['acc']==.5 for h in history['truth'])
        rows.append(dict(seed=seed,task=task,assignment=perm.tolist(),source=source,
                         displays=(X[test[:8]]>0).astype(int).tolist(),inputs=demo,
                         targets=target[test[:8]].astype(int).tolist(),history=history,
                         **{name:history[name][2]['acc'] for name in names}))
    return rows

if __name__=='__main__':
    rows=[r for seed in range(100,120) for r in run(seed)]
    Path(__file__).with_name('results.json').write_text(json.dumps(rows,indent=2)+'\n')
