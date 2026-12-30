from pathlib import Path
import sys,json,numpy as np,importlib,itertools
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r544.peers import study,observe,signal,decide
prev=importlib.import_module('experiments.541.run')
def practice(k,d):
    _,args=prev.inputs(k,d);init,E,bg=args[:3];rng=np.random.default_rng([544,k])
    pairs=rng.permutation(8).reshape(4,2);truth=np.empty(8,int)
    truth[pairs]=pairs[:,::-1]
    ids=np.stack([rng.permutation(np.arange(16)%8) for _ in range(64)])
    s=rng.choice([-1,1],ids.shape)
    conditions=np.ones((64,8))
    for j,u in enumerate(np.concatenate([rng.permutation(4) for _ in range(12)])):conditions[16+j,pairs[u]]=-1
    shuffled=(np.arange(8)+rng.integers(1,8,8))%8
    test=np.ones((7,8))
    for j,(u,v) in enumerate(itertools.combinations(range(4),2)):test[j,pairs[[u,v]].flatten()]=-1
    probes=np.stack([rng.permutation(8)[:4] for _ in range(32)])
    signs=rng.choice([-1,1],(32,8));offsets=rng.choice(384,32,replace=False)
    questions=prev.old.prev.parent.questions(k,1044)[0,:32].reshape(32,-1)
    return (init,E,bg,ids,s,conditions),truth,shuffled,test,probes,signs,offsets,questions
def run(k,d):
    training,truth,shuffle,test,probes,signs,offsets,qs=practice(k,d)
    init,E,bg=training[:3]
    T,partner,state,last,trace,corr=study(*training)
    rows=[];samples=[];worst=-1
    split=np.array([not np.isin(truth[p],p).all() for p in probes])
    for j,mask in enumerate(test):
        effects=E*mask[:,None];cases=[]
        for i,(P,q) in enumerate(zip(probes,qs)):
            ids=P.repeat(2);frames=bg[(offsets[i]+np.arange(8))%384]
            x,e,z=observe(state,last,effects,frames,ids,signs[i])
            values=signal(z,ids,T).reshape(4,2).mean(1)
            pred,chosen,flip=decide(T,e,P,values,[partner,shuffle,truth],q)
            left=np.setdiff1d(np.arange(8),P)
            v=effects[left]@q
            actual=.8*(x@q)+np.r_[v,-v]
            cost=(actual-.04)**2;loss=cost[chosen]-cost.min()
            cases.append(dict(values=values,chosen=chosen,actual=actual,pred=pred,loss=loss))
            if (j,i) in [(0,0),(6,0)] or (j<6 and loss[0]>worst):
                sample=dict(j=j,i=i,q=q.reshape(28,28),estimate=e.reshape(28,28),state=x.reshape(28,28),flip=flip,mask=mask,reference=frames[-1,0].reshape(28,28),display=(frames[-1,1]+x).reshape(28,28))
                if (j,i) in [(0,0),(6,0)]:samples.append(sample)
                if j<6 and loss[0]>worst:fail=sample;worst=loss[0]
        rows.append(cases)
    a=np.array([[v['loss'] for v in row] for row in rows])
    assert split.any()
    cost=[a[:6].mean((0,1)),a[6].mean(0),a[:6,split].mean((0,1)),a[:6,~split].mean((0,1)) if not split.all() else None]
    return dict(seed=k,d=d,cost=cost,cases=rows,partner=partner,truth=truth,shuffle=shuffle,T=T.reshape(8,28,28),trace=trace,corr=corr,probes=probes,split=split,examples=samples+[fail],accuracy=np.mean(partner==truth),win=cost[0][0]<cost[0][1])
def estimate(rows):
    idx=np.random.default_rng([544,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[np.random.default_rng([544,2]).integers(0,len(v),(50000,len(v)))].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d and r['cost'][i] is not None]) for d in (2,6) for i in range(4)]
    return dict(count=[len(x) for x in c],cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],accuracy=[stat(np.array([r['accuracy'] for r in rows if r['d']==d])-1/7) for d in (2,6)])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
