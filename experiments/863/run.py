import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r863.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source861",here.parent/'861/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample863(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[8192:16384],bits('434/code.txt',36864*k+8192,8192),bits('618/corpus.txt',36864*k+8192,8192)]).reshape(3,1024,8,12)
    p=prev.sample(k)[2]
    r=np.random.default_rng([863,k])
    m=r.random((3,1024,2,8,12)).argsort(4)<6
    return np.stack([z,np.take_along_axis(z,p[:,None,None],3)],2),m,p
def flatten(a):return a.transpose(0,2,1,3).reshape(-1,2,12)
def run(k):
    x,m,p=sample863(k)
    cost=[];data=[];direction=[]
    for j in range(3):
        with np.load(here.parent/f'862/raw{k}_{j}.npz') as old:f=encode(x[j],m[j],old['fast'],old['upper'])
        scores=[];examples=[]
        for side in [0,1]:
            order=[side,1-side]
            y=flatten(x[j])[:,order];v=flatten(m[j])[:,order]
            d=study(f[:,order],y,v,p[j] if not side else p[j].argsort(),[863,k,j,side])
            np.savez(here/f'raw{k}_{j}_{side}.npz',**d,f=f[:,order])
            score=[];pairs=[]
            for l,lag in enumerate([1,4]):
                ix=np.arange(6144,8187)+1
                truth=y[ix+lag,0]
                e=((d['pred'][l]-truth[:,None])**2).mean(2)
                def ex(t):
                    i=ix[t]
                    return dict(i=i,side=side,truth=truth[t],pred=d['pred'][l,t],code=d['code'][i-1:i+1],f=f[i-1:i+1,order],x=np.where(v[i-1:i+1],y[i-1:i+1],-1))
                pairs.append([ex(0),ex(e[:,0].argmax())]);score.append(e.mean(0))
            scores.append(score);examples.append(pairs)
        direction.append(scores)
        cost.extend(np.mean(scores,0))
        for l in range(2):data.append(examples[0][l]+examples[1][l])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,direction=direction,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([863,1]).integers(0,12,(50000,12))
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
