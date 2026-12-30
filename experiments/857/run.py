import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r857.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source845",here.parent/'845/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[28672:32768]
    code=bits('434/code.txt',36864*k+9216,4096)
    prose=bits('618/corpus.txt',221184+6144*k,4096)
    x=np.vstack([z[j:j+1024] for j in range(0,4096,1024) for z in [ink,code,prose]])
    x=x.reshape(-1,8,12)
    r=np.random.default_rng([857,k])
    m=r.random(x.shape).argsort(2)<6
    return x,m
def run(k):
    x,m=stream(k)
    old=dict(np.load(here.parent/f'856/raw{k}.npz'))
    for a in ['fast','upper','last','prior','up']:old[a]=old[a][None]
    D=live(old,x,m)
    cost=[];data=[];diag=[]
    for c,(p,y,n) in enumerate([(D['P'].reshape(-1,12),x.reshape(-1,12),1024),(D['S'],x.mean(1),128)]):
        d=risk(p,y,k,c)
        D.update({a+str(c):b for a,b in d.items()})
        for j in range(3):
            b=np.arange(len(p));ix=b[(b>=6*n)&(b//n%3==j)]
            diag.append([((d['risk'][ix]-(y[ix]-p[ix])[:,None]**2)**2).mean((0,2))]+[((d['fuse'][u]-y[u,None])**2).mean((0,2)) for u in [ix[d['var'][ix]==a] for a in [.01,.16]]])
            for name in ['inspect','fuse']:
                def ex(i):
                    return dict(i=i,truth=y[i],p=p[i],risk=d['risk'][i],var=d['var'][i],noisy=y[i]+d['noise'][i],pred=d[name][i],chosen=d['chosen'][i])
                e=((d[name][ix]-y[ix,None])**2).mean(2)
                cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    np.savez(here/f'raw{k}.npz',**D)
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,diag=diag,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([857,1]).integers(0,12,(50000,12))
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
