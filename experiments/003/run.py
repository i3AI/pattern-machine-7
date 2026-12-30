"""Mixed complete and missing observations. Run from the PM7 project."""
from pathlib import Path
import sys
import json
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'002'))
from run import base, inputs, update


def init(seed, width):
    p = base.init(100+seed)
    p[0] = np.vstack([p[0],np.zeros((1,64))])
    if width==3:
        rng=np.random.default_rng(800+seed)
        p[2]=np.column_stack([p[2],rng.normal(0,np.sqrt(2/67),64)])
        p[3]=np.zeros(3)
        p[4]=np.vstack([p[4][:2],rng.normal(0,np.sqrt(2/39),32),p[4][2:]])
    return p


def observe(tex,pairs,probe,query,offset,missing):
    x,q,y=inputs(tex,pairs,probe,query,offset,'random_pair')
    x[missing,:65]=0
    return np.column_stack([x,missing]),q,y


def evaluate(tex,p,binary,blind):
    test=np.repeat(base.NEW,8,axis=0)
    query=np.tile(np.arange(4),128)
    act=base.ACTIONS[query]
    stats=[]
    counts=[]
    for i in range(13):
        x,q,y=observe(tex,test,np.tile(np.repeat([-1,1],4),64),query,
                      np.full(512,i),np.full(512,blind))
        prob,z,_=base.forward(p,x,q,binary)
        ideal=np.zeros_like(prob)
        if blind:
            for g in range(1,5):
                ideal[np.arange(512),8+g*act]=.25
        else:
            ideal[np.arange(512),y]=1.
        stats.append([*base.metrics(prob,y),prob.max(axis=1).mean(),
                      .5*np.abs(prob-ideal).sum(axis=1).mean()])
        if binary:
            ids=(z>0)@(2**np.arange(z.shape[1]-1,-1,-1))
            counts.append(np.eye(2**z.shape[1])[ids].reshape(16,4,8,-1).sum(axis=(0,2)))
    result=dict(zip(['accuracy','nll','confidence','tv'],np.mean(stats,axis=0)))
    if binary:
        result['codes']=np.sum(counts,axis=0).astype(int).tolist()
    return result


def train(seed,mode):
    rng=np.random.default_rng(seed)
    tex=rng.uniform(.15,1.,(48,5,5))
    p=init(seed,3 if mode=='three' else 2)
    binary=mode!='continuous'
    m,v=[[np.zeros_like(w) for w in p] for _ in range(2)]
    history=[]
    for step in range(1,2001):
        x,q,y=observe(tex,base.PAIRS[rng.integers(128,size=64)],
                      rng.choice([-1,1],64),rng.integers(4,size=64),
                      rng.integers(13,size=64),rng.random(64)<.25)
        prob,_,cache=base.forward(p,x,q,binary)
        history.append(base.metrics(prob,y))
        # 001's gradient slices the first two coordinates. Generalize to width 3.
        xx,h,soft,inp,f=cache
        delta=prob.copy()
        delta[np.arange(len(y)),y]-=1
        delta/=len(y)
        df=(delta@p[6].T)*(f>0)
        ds=(df@p[4].T)[:,:soft.shape[1]]*(1-soft**2)
        dh=(ds@p[2].T)*(h>0)
        grads=[g for a,b in [(xx,dh),(h,ds),(inp,df),(f,delta)] for g in (a.T@b,b.sum(0))]
        if step==1 and mode=='continuous':
            for a,b in zip(grads,base.backward(p,cache,prob,y)):
                np.testing.assert_allclose(a,b)
        update(p,m,v,step,grads)
    visible=evaluate(tex,p,binary,False)
    masked=evaluate(tex,p,binary,True)
    assert masked['accuracy']==.25
    return dict(seed=seed,mode=mode,visible=visible,masked=masked,
                params=sum(w.size for w in p),
                stream=np.mean(np.reshape(history,(10,200,2)),axis=1).tolist())


if __name__=='__main__':
    rows=[]
    for seed in range(5):
        for mode in ['continuous','two','three']:
            r=train(seed,mode)
            print(seed,mode,*[round(r[a][b],4) for a,b in
                    [('visible','accuracy'),('visible','tv'),('masked','tv')]],flush=True)
            rows.append(r)
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
