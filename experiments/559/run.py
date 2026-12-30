from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r559.regulate import practice,choose,keys
from pm7.integrated.r557.link import train
from pm7.integrated.r556.bridge import pair,small
old=importlib.import_module('experiments.558.run')
times=old.stable.times
def inputs(k,d,j,record):
    Y,test,m,ports,roles=old.world(k,d)
    T,R=map(np.array,record['links'][2*j])
    X=small(pair(test[1-j]))[times]
    paths=(X@T)@R
    early=paths[record['decisions'][2*j][0]]
    ids=np.arange(1024)
    b=ids[m[j]&(ids%64>0)&(ids%64<63)]
    direct=X@train(small(pair(Y[1-j]))[b],Y[j,b+1])[0][2]
    target=test[j,times+1]
    np.testing.assert_allclose(((early-target)**2).mean(1),np.array(record['values'][2*j])[:,0],atol=1e-10)
    messages=np.stack([early,early*0,paths[roles==3][0],paths.mean(0),direct,target,early*0,early])
    r=np.random.default_rng([559,k,d,j])
    E=r.normal(0,.18,(8,16));a=r.integers(16,size=512)
    delta=keys[a]@E+r.normal(0,.06,(512,16))
    goals=np.repeat(np.stack([r.permutation(np.repeat([.25,-.25,0],[4,4,8])) for _ in range(32)]),8,0)
    return E,a,delta,goals,messages,target,test[1-j]
def run(k,d,record):
    costs=[];examples=[];acts=[];hits=[];predictions=[];errors=[];practice_examples=[]
    for j in (0,1):
        E,a,delta,g,M,target,src=inputs(k,d,j,record)
        H=practice(a,delta);errors.append(((H-E)**2).mean())
        practice_examples.append(dict(model=H,true=E,a=a[-1],delta=delta[-1]))
        events=list(choose(M,g,H));ids=np.stack([e[0] for e in events])
        state=np.zeros((8,16));z=[];pred=[];states=[]
        for t,idx in enumerate(ids):
            state=.8*state+np.vstack([keys,np.zeros(8)])[idx]@E
            states.append(state);z.append((state+target[t])@g[t]);pred.append(events[t][1]@g[t])
        acts.append(ids);hits.append(z);predictions.append(pred)
        v=(np.array(z)-.04)**2
        costs.extend([v.mean(0),v[128:].mean(0)])
        for t in (0,128,int((v[:,0]-v[:,1]).argmax())):
            _,out,prev,scores=events[t]
            examples.append(dict(t=t,src=src[t+63:t+65],q=g[t],disturbance=M[:,t],actual=target[t],prev=prev,forecast=out,
                combined=states[t]+target[t],scores=scores))
    return dict(seed=k,d=d,examples=examples,cost=costs,acts=acts,hits=hits,pred=predictions,errors=errors,practice=practice_examples,win=[costs[i][0]<costs[i][1] for i in (0,2)])
def estimate(rows):
    draws=np.random.default_rng([559,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],
        known=[stat(x[:,6]-x[:,5]) for x in c],direct=[stat(x[:,1]-x[:,4]) for x in c])
if __name__=='__main__':
    oldrows=json.loads((here.parent/'558/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in oldrows]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

