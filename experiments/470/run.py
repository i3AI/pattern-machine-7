from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s469',here.parent/'469/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r470.consolidation import EventStore,EventLoop
names=['Cross','Within','Once','Sparse','Tick','Frozen','Local']
def world(seed):
    r=np.random.default_rng([seed,470])
    draw=lambda:np.linalg.qr(r.normal(size=(8,8)))[0]
    A=prev.prev.world(seed)[-1][48]/.94;C=draw()
    states=[draw()]
    for w in [C]*8+[draw() for _ in range(8)]+[A,-A]*4+[C]*8:states.append(states[-1]@w)
    dur=np.r_[48,r.integers(36,69,size=32)]
    x=r.normal(size=(dur.sum(),8))*prev.prev.prev.prev.scale
    y=np.einsum('ti,tij->tj',x,np.repeat(states,dur,axis=0))+.2*r.normal(size=x.shape)
    paths=[]
    for w in [C,A,-A]:
        z=r.normal(size=(32,8));h=[]
        for _ in range(9):
            h.append(z);z=.94*z@w+np.sqrt(.19)*r.normal(size=z.shape)
        levels=np.stack(h,1)
        paths.append([levels+r.normal(size=levels.shape)/np.sqrt(32),levels+r.normal(size=levels.shape)/4])
    return x,y,dur,paths
def summarize(loss,dur,level):
    chunks=np.split(loss,np.cumsum(dur)[:-1])
    early=np.stack([z[1:8].mean(0) for z in chunks[1:]])
    m=np.stack([early[i:k].mean(0) for i,k in [(4,8),(8,16),(16,24),(24,32)]]+[loss[48:].mean(0)])
    tests=np.stack([m[0]<=.6*min(m[0,5:]),m[3]<=.6*min(m[3,5:]),m[1]<=1.2*m[1,5]+.01,m[2]<=1.2*m[2,5]+.01,
                    m[4]<=.9*m[4,5],level[0]<=.60*level[0,5],level[1]<=1.2*level[1,5]+.01,level[2]<=1.2*level[2,5]+.01])
    return dict(early=early,means=m,tests=tests,passed=tests.all(0))
def run(r,v):
    seed=r['seed'];ch,_=prev.prev.prefix(r,v)
    models=[EventLoop(EventStore(ch,k),k) for k in names[:4]]+[prev.Loop(prev.prev.Store(ch),k) for k in ['Joint','Frozen','Local']]
    x,y,dur,paths=world(seed)
    pred=[];flags=[];events=[]
    for i,(u,t) in enumerate(zip(x,y)):
        pred.append([m.predict(u) for m in models])
        row=[]
        for j,m in enumerate(models):
            mass,_,event=m.observe(u,t)
            if event is not None:
                if j==4:events.append([i,j,None,True,event[1],event[0]])
                else:events.append([i,j,*event])
            row.append(mass>.5)
        flags.append(row)
    p=np.stack(pred);loss=((p-y[:,None])**2).mean(2)
    banks=[m.maps() for m in models];probes=[]
    for u,t in paths:
        out,idx,err=map(np.stack,zip(*(prev.probe(ws,u,t) for ws in banks)))
        probes.append(dict(u=u,v=t,p=out,idx=idx,err=err))
    level=np.stack([a['err'].mean(1) for a in probes])
    return dict(seed=seed,x=x,y=y,pred=p,flags=flags,dur=dur,events=events,banks=banks,probes=probes,level=level,**summarize(loss,dur,level))
if __name__=='__main__':
    data=[run(r,v) for r,v in zip(prev.prev.load(463),prev.prev.load(465))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
