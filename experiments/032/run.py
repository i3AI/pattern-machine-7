"""Matched sensory histories with an interaction-dependent outcome."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('local_motion',here.parent/'031/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
forward=prev.forward
def clips(rng,n=None):
    if n:
        c=2*rng.integers(16,size=n)
        split=rng.integers(2,size=n)
        level=.35+.50*split+.10*rng.integers(2,size=n)
        second=rng.choice([.6,1.],size=(n,2))
    else:
        c,a,b,split=np.indices((16,2,2,2)).reshape(4,-1)
        c=2*c+1
        level=.4+.5*split
        second=.7+.15*np.stack([a,b],1)
    d=np.array([4,3,2,1,0,1,2])[None,:]*np.where(np.arange(7)<5,1,split[:,None])
    idx=(c[:,None,None]+d[:,:,None]*[-1,1])%32
    f=(np.arange(32)==idx[:,:,:,None]).astype(float)
    f[:,0]*=level[:,None,None]
    f[:,1]*=second[:,:,None]
    return f.max(2)

def train(weights,x,y,points):
    p=[a.copy() for a in weights]
    m,v=[[np.zeros_like(z) for z in p] for _ in range(2)]
    for step,start in enumerate(range(0,len(x),16),1):
        batch=prev.patches(x[start:start+16],6)
        target=y[start:start+16].transpose(0,2,1).reshape(len(batch),-1)
        h,q=forward(p,batch)
        de=(q-target)/q.size
        dh=(de@p[2].T)*(h>0)
        for j,g in enumerate([batch.T@dh,dh.sum(0),h.T@de,de.sum(0)]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if start+16 in points:yield [a.copy() for a in p]

def run(seed):
    rng=np.random.default_rng(seed)
    a,b,z=clips(rng,4096),clips(rng,2048),clips(rng)
    assert np.array_equal(z[::2,2:5],z[1::2,2:5])
    init=prev.init(rng,6,32)
    init[2]=rng.normal(0,1/np.sqrt(32),(32,2))
    init[3]=np.zeros(2)
    short,long=[next(train(init,a[:,:2],a[:,i:i+2],[4096])) for i in [3,4]]
    projection=rng.normal(size=(32,2))
    def project(p,f):
        return forward(p,prev.patches(f[:,:2],6))[0]@projection
    med=[np.median(project(p,a),axis=0) for p in [short,init]]
    def predict(p,x):
        return forward(p,prev.patches(x,6))[1].reshape(len(x),32,-1).transpose(0,2,1)
    def encode(f):
        q=[predict(p,f[:,:2]) for p in [short,long]]
        bits=[(project(p,f)>=m).reshape(len(f),32,2).transpose(0,2,1).astype(float) for p,m in zip([short,init],med)]
        return dict(short=(q[0]>=.5).astype(float),long=(q[1]>=.5).astype(float),hidden=bits[0],random=bits[1],
                    idealShort=f[:,3:5],idealLong=f[:,4:6],direct=f[:,:2]),q
    inputs,_=encode(b)
    test,probs=encode(z)
    sample=[0,1,42,43]
    def score(q,target):
        ok=((q>=.5)==target).all((1,2))
        return dict(acc=ok.mean(),paired=(ok[::2]&ok[1::2]).mean(),error=np.abs(q-target).mean(),
                    output=q[sample].tolist(),actual=target[sample].astype(int).tolist())
    source={k:score(q,z[:,j:j+2]) for k,q,j in zip(['short','long'],probs,[3,4])}
    weights=prev.init(rng,6,32)
    models={}
    for k,x in inputs.items():
        u=test[k]
        hist=[score(predict(p,u),z[:,6:7]) for p in train(weights,x,b[:,6:7],[256,2048])]
        models[k]=dict(input=u[sample].tolist(),different=(u[::2]!=u[1::2]).any((1,2)).mean(),history=hist)
    return dict(seed=seed,source=source,models=models)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(600,620)],separators=(',',':'))+'\n')
