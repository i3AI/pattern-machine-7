from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r554.recall import snapshots,select
prev=importlib.import_module('experiments.553.run')
def run(k,d,old):
    y,c,starts=prev.world(k,d)
    visits=[l for l,id in enumerate(prev.order) if id in prev.order[:l]]
    asks={int(starts[l])+6:(i,l) for i,l in enumerate(visits)}
    streams=np.repeat(y[None],7,0)
    for i,l in enumerate(visits):
        streams[i+1,(np.arange(len(y))<starts[l])&(c==prev.order[l]),1]*=-1
    np.testing.assert_array_equal(streams**2,np.broadcast_to(y**2,streams.shape))
    archive={};traces=[];samples=[];worst={}
    for t,weights in snapshots(streams):
        if (t+1)%32==0:archive[t]=weights.copy()
        if t not in asks:continue
        i,l=asks[t]
        ids=sorted([p for p in archive if p<starts[l]],reverse=True)[:40]
        match=c[ids]==c[t]
        assert match.any() and max(ids)<t-6
        ref=next(v for v in old['traces'] if v['t']==t)
        for j in (0,1):
            X=np.stack([prev.pairs(y,b)[j] for b in range(t-5,t+8)])
            Y=y[t-4:t+1,j]
            bank,alt=np.stack([archive[p][[0,i+1],j] for p in ids],1)
            w,z=select(bank,X[:5],Y)
            u,a=select(alt,X[:5],Y)
            models=np.stack([z.reshape(8,16),a.reshape(8,16),bank[match].mean(0),alt[match].mean(0),weights[0,j],bank.mean(0),np.zeros((8,16))])
            P=X[5:]@models;target=y[t+1:t+9,j]
            cost=((P-target)**2).mean((1,2))
            np.testing.assert_allclose(cost[4],ref['loss'][j][1],atol=1e-11)
            e=dict(t=t,j=j,l=l,age=t-np.array(ids),same=match,w=w,u=u,loss=cost,mass=w[match].sum()-match.mean(),
                   x=y[t-1:t+1,1-j],message=X[5],out=P[:,0],target=target[0],prior=ref['loss'][j][4])
            traces.append(e)
    return dict(seed=k,d=d,traces=traces,cost=[np.mean([v['loss'] for v in traces[j::2]],0) for j in (0,1)],
        mass=[np.mean([v['mass'] for v in traces[j::2]]) for j in (0,1)],
        win=[sum(e['loss'][1]-e['loss'][0] for e in traces[j::2])>0 for j in (0,1)])
def estimate(rows):
    draws=np.random.default_rng([554,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    groups=[([r for r in rows if r['d']==d],j) for d in (3,9) for j in (0,1)]
    c=[np.array([r['cost'][j] for r in g]) for g,j in groups]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],
        labeled=[[stat(a-x[:,2]) for a in x.T] for x in c],
        mass=[stat(np.array([r['mass'][j] for r in g])) for g,j in groups],
        prior=[np.mean([e['prior'] for r in g for e in r['traces'][j::2]]) for g,j in groups])
if __name__=='__main__':
    old=json.loads((here.parent/'553/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in old]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

