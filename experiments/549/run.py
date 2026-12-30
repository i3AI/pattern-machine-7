from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r549.choose import choose
from pm7.integrated.r548.state import track,keys
old=importlib.import_module('experiments.548.run')
m=old.masks[0]
def inputs(k,d):
    B,w,last,a,obs,truth,q,ids,hits=old.world(k,d)
    args=old.prev.inputs(k,d)[1]
    state=list(old.control(*args))[-1][2][1]
    delta=truth-.8*np.vstack([state,truth[:-1]])
    effects=np.stack([delta[np.where(a%8==j)[0][0]]*keys[a[np.where(a%8==j)[0][0]],j] for j in range(8)])
    np.testing.assert_allclose(keys[a]@effects,delta,atol=1e-12)
    return B,w,last,q,state,effects,obs-truth
def run(k,d):
    B,w,last,q,state,E,noise=inputs(k,d)
    agent=choose(B,w,last,m,q);event=next(agent)
    acts=[];hits=[];actual=[];vis=[];data=[]
    for t,g in enumerate(q):
        a,scores,out,pix=event
        state=.8*state+np.vstack([keys[a]@E,np.zeros(784)])
        z=(state+noise[t])[:,m]
        acts.append(np.r_[a,16]);hits.append(state@g)
        actual.append(state);vis.append(z)
        data.append((scores,out,pix))
        try:event=agent.send(z[:6])
        except StopIteration:assert t==191
    actual=np.array(actual);vis=np.array(vis);acts=np.array(acts);hits=np.array(hits)
    trace=list(track(B[:3],w,last,m,acts[:,0],vis[:,0]))
    pred=np.stack([e[0][:6] for e in trace])
    np.testing.assert_allclose(pred[:,3],np.stack([v[1][0] for v in data]),atol=1e-11)
    diff=(pred-actual[:,0,None])*(~m)
    loss=(hits-.04)**2
    v=[loss,(diff**2).sum(2)/sum(~m),((diff*q[:,None]).sum(2))**2]
    costs=[x[s].mean(0) for s in [slice(None),slice(0,16),slice(96,None)] for x in v]
    samples=[]
    for t in [0,160,int(loss[:,0].argmax())]:
        scores,out,pix=data[t]
        p=np.zeros(784);p[m]=pix
        z=np.zeros((7,784));z[:,m]=vis[t]
        samples.append(dict(t=t,q=q[t].reshape(28,28),scores=scores,out=np.vstack([out,p]).reshape(-1,28,28),
            target=actual[t].reshape(-1,28,28),x=z.reshape(-1,28,28),readers=pred[t].reshape(-1,28,28)))
    return dict(seed=k,d=d,cost=costs,samples=samples,acts=acts,hits=hits,values=v[1:],win=[costs[0][0]<costs[0][j] for j in (5,6)])
def estimate(rows):
    draws=np.random.default_rng([549,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(9)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],privileged=[stat(c[j][:,6]-c[j][:,3]) for j in (0,9)])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

