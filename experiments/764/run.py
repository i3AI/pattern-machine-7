import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r764.unit import Fusion
names=['Predict','Vary','Random','Full','Fresh']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def run(k):
    x,ids=source(k);f=Fusion();r=np.random.default_rng([764,k])
    t=np.arange(7,len(x),4);ix=r.random((len(t),16)).argsort(1)
    X=np.column_stack([x[t[:,None]-np.arange(1,7)].reshape(len(t),96),np.ones(len(t))])
    outputs=[];votes=[]
    for i in range(0,len(x),64):
        b=(t>=i)&(t<i+64)
        v=f.block(x[i:i+64],ix[b]);votes.append(v)
        outputs.append(f.decide(v,X[b],x[t[b]],ix[b]))
    a,p,w=zip(*outputs);a=np.vstack(a);p=np.vstack(p);v=np.vstack(votes)
    def hidden(q):return np.take_along_axis(q,ix[:,None,8:],axis=2)
    raw=hidden(np.concatenate([p,p[:,:1]],1)).clip(0,1)
    z=np.concatenate([a,raw[:,:1]],1)
    y=hidden(x[t,None])[:,0]
    for key,val in [('votes',v),('pred',z),('priors',p),('index',ix),('weights',w)]:np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[]
    for j,out in enumerate([z,raw]):
        for phase in range(5):
            I=np.flatnonzero(t//4480==phase)
            e=((out[I]-y[I,None])**2).mean(2);scores.append(e.mean(0))
            def ex(i):
                a=I[i];b=t[a]
                return dict(t=int(b),x=x[b-6:b],pred=out[a],true=y[a],index=ix[a],shown=x[b,ix[a,:8]],votes=v[a],w=w[b//64],prior=raw[a])
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([764,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
