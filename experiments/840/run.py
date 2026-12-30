import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r840.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[16384:20480]
    code=bits('434/code.txt',36864*k+23040,4096)
    prose=bits('618/corpus.txt',196608+6144*k,4096)
    x=np.vstack([z[j:j+1024] for j in (0,1024,2048,3072) for z in [ink,code,prose]])
    ranks=np.random.default_rng([840,k]).random(x.shape).argsort(1).argsort(1)
    return x,ranks<6,(ranks>=6)&(ranks<9)
def run(k):
    y,m,t=stream(k)
    with np.load(here.parent/f'839/raw{k}.npz') as z:D=forward(z,y,m)
    x,v,h=[z.reshape(-1,16,12) for z in (y,m,t)]
    D.update(repair(x,v,h,D))
    np.savez(here/f'raw{k}.npz',**D)
    hidden=~(v|h)
    cost=[];data=[]
    P=D['P']
    count=hidden.sum(1)
    T=(x*hidden).sum(1)/np.maximum(1,count)
    B=(P*hidden[:,None]).sum(2)/np.maximum(1,count[:,None])
    for j in range(3):
        b=np.arange(len(v))
        idx=b[(b>=384)&(b//64%3==j)]
        for block in [False,True]:
            def ex(i):
                return dict(i=i,x=np.where(v[i],x[i],-1),mask=hidden[i],truth=x[i],pred=P[i],mean=T[i],estimate=B[i],
                    prior=D['A'][i],past=D['H'][i],w=D['w'][i],q=D['Q'][16*i:16*i+16])
            if block:
                e=np.square(B[idx]-T[idx,None])*(count[idx,None]>0)
                cost.append(e.sum((0,2))/(count[idx]>0).sum())
                worst=(e[:,0].sum(1)/(count[idx]>0).sum(1)).argmax()
            else:
                e=np.square(P[idx]-x[idx,None])*hidden[idx,None]
                cost.append(e.sum((0,2,3))/hidden[idx].sum())
                worst=e[:,0].sum((1,2)).argmax()
            data.append([ex(idx[0]),ex(idx[worst])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([840,1]).integers(0,12,(50000,12))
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
