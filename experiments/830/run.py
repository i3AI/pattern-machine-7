import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r830.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sources(k):
    a=digits(k)[:2048,1:13,1:13].reshape(-1,144)
    raw=(here.parent/'434/code.txt').read_bytes()
    b=np.unpackbits(np.frombuffer(raw,np.uint8,2048*18,k*2048*18)).reshape(-1,144)
    joint=np.stack([a.reshape(32,64,144),b.reshape(32,64,144)],1).reshape(-1,144)
    s=np.random.default_rng([830,k]).integers(4,size=len(joint))
    return joint[:,:48],joint[:,48:96].reshape(-1,4,12),joint[:,96:],s

def run(k):
    X,M,Y,S=sources(k);n=3072
    lower,shadow,upper,avg,labels=learn_shared(X[:n],M[np.arange(n),S[:n]],S[:n],Y[:n])
    x,m,y,s=[z[n:] for z in [X,M,Y,S]]
    R=choose(x,upper,avg,s)
    A=R.argmax(2)
    seen=m[np.arange(len(x))[:,None],A]
    P=predict(x,seen,A,lower,shadow)
    np.savez(here/f'raw{k}.npz',R=R,A=A,P=P,labels=labels,lower=lower,shadow=shadow,upper=upper)
    err=((P-y[:,None])**2).mean(2)
    def ex(i):
        return dict(i=i,x=x[i],pred=P[i],truth=y[i],rank=R[i],choice=A[i],observed=seen[i])
    data=[];cost=[];shares=[]
    for h in (0,1):
        ids=np.flatnonzero(np.arange(len(x))//64%2==h)
        for idx in [ids,ids[:256],ids[256:]]:
            cost.append(err[idx].mean(0));shares.append(np.eye(4)[A[idx]].mean(0))
            data.append([ex(idx[0]),ex(idx[err[idx,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,shares=shares,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([830,1]).integers(0,12,(50000,12))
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
