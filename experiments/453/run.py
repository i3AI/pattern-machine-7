from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'434')]
from motion import world
from pm7.integrated.r453.summary import features,moments,encode,fit,scale
edges=[0,2048,*range(4096,7169,384)]
def data(domain):
    if domain:
        raw=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8)
        return np.unpackbits(raw[:,None],axis=1).reshape(-1,64,8).astype(float)*2-1
    r=np.random.default_rng(453)
    a=r.normal(size=(7168*64+1,8)).view(complex);a[1:]*=np.sqrt(1-.94**2)
    steps=.94*np.exp(.75j*(2*r.integers(2,size=(448,4))-1))
    for block,k in enumerate(steps):
        for i in range(block*1024,(block+1)*1024):a[i+1]+=a[i]*k
    return 2*np.tanh(a[1:].view(float).reshape(-1,64,8)@world(43200)[4]/2)

def order(domain,shuffle):
    r=np.random.default_rng([453,domain])
    return np.concatenate([r.permutation(np.arange(i,j)) if shuffle else np.arange(i,j) for i,j in zip(edges,edges[1:])])

def run(domain,shuffle):
    y=data(domain)[order(domain,shuffle)]
    assert y.shape==(7168,64,8)
    f=features(y);z=encode(f)
    targets=moments(y,4)
    rows=[];examples=[]
    for lead in (1,4):
        src=slice(2048,4096-lead);t=targets[2048+lead:4096]
        mean=t.mean(0)
        preds={'Constant':np.broadcast_to(mean,targets.shape),'Persist':targets}
        for k,v in z.items():
            x=scale(v,v[src])
            preds[k]=mean+x@fit(x[src],t-mean)
        names=list(preds)
        loss=[]
        for i,j in zip(edges[2:],edges[3:]):
            p=np.stack([v[i:j-lead] for v in preds.values()])
            loss.append(((p-targets[i+lead:j])**2).mean((1,2)))
            examples.append(dict(i=i,lead=lead,block=y[i],target=targets[i+lead],out=p[:,0],
                                 codes=[mean,targets[i],*[v[i] for v in z.values()]]))
        rows.append(loss)
    return dict(domain=domain,shuffle=shuffle,names=names,loss=np.array(rows),examples=examples)

def evaluate(a,b):
    loss=a['loss'];ctrl=b['loss']
    rel=loss.mean(1)/loss.mean(1)[:,:1];sh=ctrl.mean(1)/ctrl.mean(1)[:,:1]
    count=(loss<=.95*loss[:,:,:1]).sum(1)
    good=(rel<=.95)&(count>=6)&(sh>.95)
    a.update(rel=rel,control=sh,count=count,good=good,opportunity=bool(good.all(0).any()),
             slopes=bool(good[:,3].all()),joint=bool(good[:,5].all()),mean=bool(good[:,2].all()))
if __name__=='__main__':
    out=[]
    for d in (0,1):
        a,b=run(d,False),run(d,True)
        evaluate(a,b);out.extend([a,b])
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
