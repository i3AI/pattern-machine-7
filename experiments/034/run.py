"""Learn a local binary code and freeze it for a withheld forecast."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('interaction',here.parent/'032/run.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
patch=base.prev.patches
forward=base.forward

def clips(rng,n=None):
    if n:
        center=2*rng.integers(16,size=n)
        contact=rng.integers(3,6,size=n)
        cue=rng.integers(2,size=n)
        level=.35+.5*cue+.1*rng.integers(2,size=n)
        other=rng.choice([.6,1.],size=(n,2))
    else:
        contact,center,left,right,cue=np.indices((3,16,2,2,2)).reshape(5,-1)
        contact+=3
        center=2*center+1
        level=.4+.5*cue
        other=.7+.15*np.stack([left,right],1)
    delta=contact[:,None]-np.arange(8)
    d=np.where(delta>=0,delta,-delta*cue[:,None])
    idx=(center[:,None,None]+d[:,:,None]*[-1,1])%32
    f=(np.arange(32)==idx[:,:,:,None]).astype(float)
    f[:,0]*=level[:,None,None]
    f[:,1]*=other[:,:,None]
    return f.max(2)

def network(rng,o):
    p=base.prev.init(rng,6,32)
    p[2]=rng.normal(0,1/np.sqrt(32),(32,o))
    p[3]=np.zeros(o)
    return p

def backward(p,x,h,de):
    dh=(de@p[2].T)*(h>0)
    return dh@p[0].T,[x.T@dh,dh.sum(0),h.T@de,de.sum(0)]

def frames(x):return x.reshape(-1,32,x.shape[-1]).transpose(0,2,1)
def unpatch(dx):
    # A cell contributes to each neighboring output, sum all paths.
    block=dx.reshape(-1,32,2,13)
    return sum(np.roll(block[:,:,:,j],j-6,axis=1) for j in range(13)).reshape(-1,2)

def pretrain(init,x,y,hard):
    p=[z.copy() for z in init]
    m,v=[[np.zeros_like(z) for z in p] for _ in range(2)]
    for step,i in enumerate(range(0,len(x),16),1):
        raw=patch(x[i:i+16],6)
        h,s=forward(p[:4],raw)
        code=patch(frames((s>=.5).astype(float) if hard else s),6)
        a,q=forward(p[4:],code)
        t=y[i:i+16].transpose(0,2,1).reshape(q.shape)
        dx,g=backward(p[4:],code,a,(q-t)/q.size)
        _,f=backward(p[:4],raw,h,unpatch(dx)*s*(1-s))
        for j,d in enumerate(f+g):
            m[j]=.9*m[j]+.1*d
            v[j]=.999*v[j]+.001*d*d
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return p
def predict(p,x):return frames(forward(p,patch(x,6))[1])
def encode(p,x):return (predict(p[:4],x)>=.5).astype(float)
sample=[0,1,128,129,256,257]
def score(q,y):
    ok=((q>=.5)==(y>=.5)).all((1,2))
    return dict(exact=ok.mean(),paired=(ok[::2]&ok[1::2]).mean(),error=np.abs(q-y).mean(),
                frame=((q>=.5)==(y>=.5)).all(2).mean(0).tolist(),output=q[sample].tolist(),actual=y[sample].tolist())
def run(seed):
    rng=np.random.default_rng(seed)
    a,b,z=clips(rng,4096),clips(rng,2048),clips(rng)
    init=network(rng,2)+network(rng,5)
    weights=network(rng,1)
    results={}
    for hard,label in [(True,'bits'),(False,'soft')]:
        for kind in ['broad','target','direct']:
            if kind=='direct':
                f=np.concatenate([a,b])
                p=pretrain(init[:4]+weights,f[:,:2],f[:,7:8],hard)
            else:
                times=[2,3,4,5,6] if kind=='broad' else [7]*5
                p=pretrain(init,a[:,:2],a[:,times],hard)
            def code(f):
                raw=predict(p[:4],f[:,:2])
                return (raw>=.5).astype(float) if hard else raw
            u=code(z)
            decoder=p[4:] if kind=='direct' else next(base.train(weights,code(b),b[:,7:8],[2048]))
            m=dict(input=u[sample].tolist(),different=(u[::2]!=u[1::2]).any((1,2)).mean(),
                   final=score(predict(decoder,u),z[:,7:8]))
            if kind!='direct':m['source']=score(predict(p[4:],u),z[:,times])
            results[label+kind]=m
    return dict(seed=seed,models=results,raw=z[sample,:2].tolist())
if __name__=='__main__':
    rng=np.random.default_rng(0)
    x=rng.normal(size=(2,2,32))
    d=rng.normal(size=(64,26))
    assert np.isclose((patch(x,6)*d).sum(),(x*frames(unpatch(d))).sum())
    (here/'results.json').write_text(json.dumps([run(i) for i in range(640,660)],separators=(',',':'))+'\n')
