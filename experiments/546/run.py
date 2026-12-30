from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r546.unit import control,watch,inputs_at,image
prev=importlib.import_module('experiments.541.run')
movies=importlib.import_module('experiments.535.run')
periods=[slice(0,16),slice(96,192),slice(192,208),slice(288,384),slice(None)]
times=np.array([i for i in range(1152) if i%24 in (4,8,12,16)])
idx=np.where(np.arange(384)%12!=11)[0]
active=2113+2*idx
def run(k,d,archive,old):
    prefix,args=prev.inputs(k,d)
    bg,q=args[2:4]
    events=list(control(*args));ref=list(prev.play(*args))
    def join(t,i):return np.concatenate([events[t][i],ref[t][i][[0,2,5,1]]])
    acts=np.stack([join(t,1) for t in range(384)])
    hits=np.array([join(t,2)@g for t,g in enumerate(q)])
    np.testing.assert_allclose(hits[:,2:],np.array(old['hits'])[:,[0,2,5,1]],atol=1e-12)
    loss=(hits-.04)**2
    examples=[]
    for t in [0,192,360,int(loss[:,0].argmax())]:
        examples.append(dict(t=t,q=q[t].reshape(28,28),ref=bg[t,0].reshape(28,28),
            fields=[join(t,i).reshape(-1,28,28) for i in (3,4,5,2)]))
    b=bg.copy();b[:,1]=np.stack([e[5][0] for e in events])
    y=np.concatenate([movies.world(k),prefix,b.reshape(-1,28,28)]).clip(0,1)
    snaps=[]
    outs=dict(watch(y,{768,1152,len(y)},set(np.r_[times,active]),snaps))
    o=np.stack([outs[t] for t in times])
    targets=y[times[:,None]+[1,3]]
    values=np.concatenate([((o-targets)**2).mean((2,3))[...,None],np.array(archive['values'])[:,:2,4:]],-1)
    np.testing.assert_allclose(values[:,:,2],((y[times,None]-targets)**2).mean((2,3)))
    probes=[];samples=[]
    for i,t in enumerate(times[128:],128):
        x,p=inputs_at(y[t],y[t-1])
        z=np.array([[image(p+x@w) for w in pair] for pair in snaps]).clip(0,1)
        probes.append(((z-targets[i])**2).mean((2,3)))
        if t%192==12:
            a=archive['samples'][2+3*((k+t//192)%2)]
            assert a['t']==t
            samples.append(dict(t=t,x=y[t-1:t+1],out=o[i],frozen=z,roll=[l['out'][4] for l in a['levels'][:2]],target=targets[i]))
    probes=np.array(probes)
    vis=np.array([[((f-y[t+1])**2).mean() for f in (outs[t][0],y[t])] for t in active])
    cost=[loss[s].mean(0) for s in periods]
    scenes=[]
    for j,g in enumerate(movies.split(k)[6:8]):
        cost.extend(values[g].mean(0))
        for z in probes[g[-32:]-128].mean(0):
            cost.extend(np.c_[z,values[g[-32:],:,1:].mean(0)])
        ids=np.where((idx//96+k)%2==j)[0]
        cost.append(vis[ids].mean(0))
        t=active[ids[(vis[ids,0]-vis[ids,1]).argmax()]]
        scenes.append(dict(t=t,x=y[t-1:t+1],out=outs[t][0],target=y[t+1]))
    return dict(seed=k,d=d,cost=cost,acts=acts,hits=hits,examples=examples,values=values,probes=probes,vis=vis,
        scenes=scenes,samples=sorted(samples,key=lambda a:(a['t']//192+k)%2),win=[cost[3][0]<cost[3][-1]])
def estimate(rows):
    draws=np.random.default_rng([546,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(23)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    archive,old=[json.loads((here.parent/n/'results.json').read_text()) for n in ('535','541')]
    rows=[run(r['seed'],r['d'],archive[r['seed']],r) for r in old]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

