from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s466',here.parent/'466/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r469.loop import Loop
names=['Joint','Frozen','Local','Told','Scrambled']
def world(seed):
    r=np.random.default_rng([seed,469])
    draw=lambda:np.linalg.qr(r.normal(size=(8,8)))[0]
    A=prev.world(seed)[-1][48]/.94;C=draw()
    states=[draw()]
    for w in [C]*8+[draw() for _ in range(8)]+[A,-A]*4+[C]*8:states.append(states[-1]@w)
    dur=np.r_[48,r.integers(36,69,size=32)]
    x=r.normal(size=(dur.sum(),8))*prev.prev.prev.scale
    y=np.einsum('ti,tij->tj',x,np.repeat(states,dur,axis=0))+.2*r.normal(size=x.shape)
    paths=[]
    for w in [C,A,-A]:
        z=r.normal(size=(32,8));h=[]
        for _ in range(9):
            h.append(z);z=.94*z@w+np.sqrt(.19)*r.normal(size=z.shape)
        levels=np.stack(h,1)
        paths.append([levels+r.normal(size=levels.shape)/np.sqrt(32),levels+r.normal(size=levels.shape)/4])
    return x,y,dur,paths
def probe(bank,u,v):
    ws=np.concatenate([np.zeros((1,8,8)),bank])
    choices=u[:,None]@ws
    loss=((choices[:,:,:-1]-u[:,None,1:])**2).sum(3)
    idx=(loss[:,:,:-2]+loss[:,:,1:-1]).argmin(1)
    p=choices[np.arange(len(u))[:,None],idx,np.arange(2,8)]
    return p,idx,((p-v[:,3:])**2).mean((1,2))
def summarize(loss,dur,level):
    chunks=np.split(loss,np.cumsum(dur)[:-1])
    early=np.stack([z[1:8].mean(0) for z in chunks[1:]])
    means=np.stack([early[i:k].mean(0) for i,k in [(4,8),(8,16),(16,24),(24,32)]]+[loss[48:].mean(0)])
    def tests(j):
        return [*[means[i,j]<=.6*min(means[i,1:3]) for i in (0,3)],*[means[i,j]<=1.2*means[i,1]+.01 for i in (1,2)],
         means[4,j]<=.9*means[4,1],level[0,j]<=.6*min(level[0,1],level[0,4]),*[level[i,j]<=1.2*level[i,1]+.01 for i in (1,2)]]
    return dict(early=early,means=means,tests=tests(0),passes=all(tests(0)),opportunity=all(tests(3)))
def run(r,v):
    seed=r['seed'];ch,_=prev.prefix(r,v);x,y,dur,paths=world(seed)
    models=[Loop(prev.Store(ch),k) for k in names];pred=[];masses=[];events=[];ex=[]
    starts=set(np.cumsum(dur)[:-1])
    for i,(u,t) in enumerate(zip(x,y)):
        pred.append([z.predict(u) for z in models])
        row=[]
        for j,z in enumerate(models):
            mass,pair,event=z.observe(u,t,i in starts if j==3 else None)
            if event is not None:events.append([i,j,*event])
            row.append(mass)
            if j==0 and (i in starts or i-1 in starts):
                ex.append(dict(i=i,pair=pair,maps=z.maps()))
        masses.append(row)
    pred=np.array(pred);loss=((pred-y[:,None])**2).mean(2)
    banks=[z.maps() for z in models]
    probe_rows=[]
    for u,v in paths:
        p,idx,err=map(np.stack,zip(*(probe(z,u,v) for z in banks)))
        probe_rows.append(dict(u=u,v=v,p=p,idx=idx,err=err))
    level=np.stack([z['err'].mean(1) for z in probe_rows])
    return dict(seed=seed,x=x,y=y,dur=dur,pred=pred,masses=masses,events=events,examples=ex,banks=banks,probes=probe_rows,level=level,
                **summarize(loss,dur,level))
if __name__=='__main__':
    data=[run(a,b) for a,b in zip(prev.load(463),prev.load(465))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
