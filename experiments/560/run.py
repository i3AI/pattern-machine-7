from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r560.project import projections,fit
from pm7.integrated.r556.bridge import pair,small
from pm7.integrated.r548.state import keys
old=importlib.import_module('experiments.558.run')
def tasks(k,d,j):
    r=np.random.default_rng([559,k,d,j])
    E=r.normal(0,.18,(8,16));a=r.integers(16,size=512)
    delta=keys[a]@E+r.normal(0,.06,(512,16))
    g=np.repeat(np.stack([r.permutation(np.repeat([.25,-.25,0],[4,4,8])) for _ in range(32)]),8,0)
    return E,g
def run(k,d,ref,act):
    Y,test,m,ports,roles=old.world(k,d)
    ids=np.arange(1024);tt=old.stable.times
    cost=[];values=[];samples=[];acts=[];codes=[]
    for j in (0,1):
        u=1-j;p=ref['decisions'][2*j][0]
        B=pair(ports[p])
        W=projections(B,np.where(m[:,:,None],Y[:2],np.nan),m,np.random.default_rng([560,k,d,p]))
        codes.append(W)
        a=ids[m[u]&(ids%64>0)];b=ids[m[j]&(ids%64>0)&(ids%64<63)]
        X=small(pair(Y[u]));Z=small(pair(test[u]))[tt]
        messages=[];out=[]
        for w in W:
            T,R=fit(X,B,Y[j],a,b,w)
            messages.append(Z@T);out.append(messages[-1]@R)
        P=np.stack(out+[np.zeros_like(out[0])],1)
        target=test[j,tt+1]
        err=((P-target[:,None])**2).mean(2)
        E,g=tasks(k,d,j);H=np.array(act['practice'][j]['model'])
        actions=[];outcomes=[];pred=[];prev=np.zeros((7,16));true=prev.copy()
        for t,q in enumerate(g):
            v=(P[t]+.8*prev)[:,None]+keys@H
            choices=((v@q-.04)**2).argmin(1)
            actions.append(choices)
            prev=.8*prev+keys[choices]@H
            true=.8*true+keys[choices]@E
            outcomes.append((target[t]+true)@q);pred.append((P[t]+prev)@q)
        loss=(np.array(outcomes)-.04)**2
        np.testing.assert_array_equal(np.array(actions)[:,3],np.array(act['acts'][j])[:,0])
        np.testing.assert_allclose(np.array(outcomes)[:,3],np.array(act['hits'][j])[:,0],atol=1e-10)
        np.testing.assert_allclose(err[:,3],np.array(ref['values'][2*j])[:,0],atol=1e-10)
        values.extend([err,loss]);cost.extend([err.mean(0),loss.mean(0)]);acts.append(actions)
        for t in (0,128,int((loss[:,0]-loss[:,3]).argmax())):
            samples.append(dict(t=t,port=p,src=test[u,tt[t]-1:tt[t]+1],messages=[z[t] for z in messages],out=P[t],target=target[t],q=g[t],pred=pred[t],hits=outcomes[t],buttons=H,true=E))
    return dict(seed=k,d=d,cost=cost,values=values,samples=samples,acts=acts,codes=codes,win=[v[0]<v[3] for v in cost])
def estimate(rows):
    draws=np.random.default_rng([560,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(4)]
    def fx(j):return [[stat(a-x[:,j]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=fx(0),variance=fx(1),arithmetic=fx(4),full=fx(5))
if __name__=='__main__':
    A,B=[json.loads((here.parent/n/'results.json').read_text()) for n in ('558','559')]
    rows=[run(r['seed'],r['d'],r,s) for r,s in zip(A,B)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

