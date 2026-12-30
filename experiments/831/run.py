import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r831.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    r=np.random.default_rng([831,k])
    perm=np.r_[r.permutation(12),12+r.permutation(12)]
    y=np.zeros((6144,24))
    raw=(here.parent/'434/code.txt').read_bytes()
    images=digits(k)
    for j in range(2):
        for i in range(4-2*j):
            t=3072*j+i*1536
            a=2048+256*j+64*i
            y[t:t+768,j*12:j*12+12]=images[a:a+64,1:13,1:13].reshape(768,12)
            y[t+768:t+1536,j*12:j*12+12]=np.unpackbits(np.frombuffer(raw,np.uint8,1152,36864*k+4608*j+1152*i)).reshape(768,12)
    return y[:,perm],perm,r

def metrics(y,D):
    P=D['short'][[0,1,2,0,0,0]]
    Q=D['long']
    cost=[];data=[]
    for visit,lane in [(6,0),(7,0),(2,0),(3,0),(6,1),(7,1)]:
        for h in (4,1,2):
            t=np.arange(visit*768,(visit+1)*768-h)
            j=slice(12*lane,12*lane+12)
            pred=P[:,t,j]*(4-h)/3+Q[:,t,j]*(h-1)/3
            e=np.square(pred-y[t+h,j]).mean(2)
            cost.append(e.mean(1))
            def ex(b):
                i=t[b];n=12 if i<3072 else 24
                return dict(i=i,h=h,lane=lane,x=y[i-2:i+1,:n],pred=pred[:,b],truth=y[i+h,j],m=P[:,i-1:i+1,:n],pool=D['mean'][i-1:i+1,:n],edge=D['edges'][i//128,:,j])
            data.append([ex(0),ex(e[0].argmax())])
    return np.stack(cost),data

def run(k):
    y,perm,r=stream(k)
    D={h:np.array(z) for h,z in run_stream(y,perm,r).items()}
    np.savez(here/f'raw{k}.npz',**D)
    cost,data=metrics(y,D)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([831,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
