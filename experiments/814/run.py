import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r814.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255
def flatten(I):
    return I[:,1:13,1:13].reshape(-1,2,2,3,2,2,3).transpose(0,1,4,2,5,3,6).reshape(-1,144)
def square(X):
    return X.reshape(*X.shape[:-1],2,2,3,3).swapaxes(-3,-2).reshape(*X.shape[:-1],6,6) if X.shape[-1]==36 else X.reshape(*X.shape[:-1],3,3)
def tasks(k):
    r=np.random.default_rng([814,k]);perm=np.concatenate([r.permutation(36)+36*j for j in range(4)])
    R=r.normal(size=(144,21))
    return perm,R,[r.integers(j,size=1024) for j in (16,4)]
def run(k):
    I=digits(k);X=flatten(I);f=Field();perm,R,tasks_=tasks(k)
    outputs=[np.zeros((1024,6,w)) for w in [9,36]];truth=[a[:,0].copy() for a in outputs]
    f.add(X[:2048])
    for i in range(0,1024,256):
        f.fit();M=f.models(perm,R)
        for a,L in enumerate([16,4]):
            for j in range(L):
                W,idx=f.query(M,j,a)
                n=i+np.flatnonzero(tasks_[a][i:i+256]==j)
                x=X[2048+n]
                outputs[a][n]=f.mean[idx]+np.einsum('ni,mij->nmj',x-f.mean,W)
                truth[a][n]=x[:,idx]
        f.add(X[2048+i:2304+i])
    data=[];cost=[]
    for h,(p,y) in enumerate(zip(outputs,truth)):
        np.save(here/f'p{k}_{h}.npy',p)
        P=square(p);T=square(y)
        loss=((P-T[:,None])**2).mean((2,3))
        reg=T.mean(2).max(1)[:,None]-np.take_along_axis(T.mean(2),P.mean(3).argmax(2),1)
        def ex(i):return dict(i=i+2048,j=tasks_[h][i],image=I[i+2048,1:13,1:13],pred=P[i],truth=T[i])
        for v in [loss,reg]:
            cost.append(v.mean(0));data.append([ex(0),ex(v[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([814,1]).integers(0,12,(50000,12))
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
