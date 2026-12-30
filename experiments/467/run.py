from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s466',here.parent/'466/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r467.events import Reader
names=['Joint','Local','Broken','Window','Told']
def setup(z):
    seed=z['seed'];r=np.random.default_rng([seed,467])
    laws=prev.world(seed)[-1][::48][[1,2,0]]/.94
    h=np.linalg.qr(r.normal(size=(8,8)))[0];order=r.permutation(np.repeat(np.arange(4),12))
    durations=np.r_[48,r.integers(36,69,size=48)]
    world=[h]
    for j in order:world.append(world[-1]@(laws[j] if j<3 else np.linalg.qr(r.normal(size=(8,8)))[0]))
    x=r.normal(size=(durations.sum(),8))*prev.prev.prev.scale
    y=np.einsum('ti,tij->tj',x,np.repeat(world,durations,axis=0))+.2*r.normal(size=x.shape)
    return x,y,order,durations

def gain(z):
    seed=z['seed'];p=prev.prev
    _,x,y=p.world(seed)
    a,d,_,f,g,_,_,_=p.forecast(x,y,z['bank'])
    r=p.Gain(4)
    for i,t in enumerate(f):r.observe(t,d[i,0],y[i,34]-a[i,0])
    return r.r.w[:,0]
def summaries(loss,alarms,order,durations):
    t=np.cumsum(durations)[:-1]
    near=t[:,None]+np.arange(1,8)
    stable=np.concatenate([np.arange(i+16,i+n) for i,n in zip(t,durations[1:])])
    windows=[np.arange(48),np.arange(48,len(loss)),t,near[order<3].ravel(),near[order==3].ravel(),stable]
    means=np.stack([loss[i].mean(0) for i in windows])
    tests=[means[3,0]<=.65*means[3,1],means[3,0]<=.8*means[3,2],means[1,0]<=.9*means[1,1],means[1,0]<=.9*means[1,3],
           means[5,0]<=1.1*means[5,1]+.01,means[4,0]<=1.15*means[4,1]+.01]
    return dict(means=means,tests=tests,passes=all(tests),viable=means[3,4]<=.65*means[3,1],
        timely=(alarms[t]|alarms[t+1]).sum(0),false=alarms[stable].sum(0),stable=len(stable),early=loss[near].mean(1))
def run(v,b):
    assert v['seed']==b['seed']
    x,y,order,durations=setup(v);beta=gain(b)
    bank=np.stack([np.zeros((8,8)),*v['saved']])
    readers=[Reader(k,np.roll(bank,(-3,-3),axis=(1,2)) if k=='Broken' else bank,beta) for k in names]
    boundaries=set(np.cumsum(durations)[:-1]);trace=[];examples=[];pred=[];alarms=[]
    for i,(u,t) in enumerate(zip(x,y)):
        p=np.stack([u@r.w for r in readers]);pred.append(p)
        trace.append([readers[0].idx,readers[0].gain])
        alarms.append([r.update(u,t,i in boundaries)[0] for r in readers])
    pred=np.stack(pred);alarms=np.array(alarms);loss=((pred-y[:,None])**2).mean(2)
    return dict(seed=v['seed'],order=order,durations=durations,x=x,y=y,pred=pred,alarms=alarms,trace=trace,beta=beta,
                **summaries(loss,alarms,order,durations))
if __name__=='__main__':
    data=[run(a,b) for a,b in zip(prev.load(466),prev.load(464))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
