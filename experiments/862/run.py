import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r862.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source861",here.parent/'861/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample862(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[19968:24064],bits('434/code.txt',36864*k+29952,4096),bits('618/corpus.txt',36864*k+29952,4096)]).reshape(3,512,8,12)
    p=prev.sample(k)[2]
    r=np.random.default_rng([862,k])
    m=r.random((3,512,2,8,12)).argsort(4)<6
    m[:,256:]=(np.arange(12)-r.integers(12,size=(3,256,2,1,1)))%12<6
    return np.stack([z,np.take_along_axis(z,p[:,None,None],3)],2),m,p
def run(k):
    x,m,p=sample862(k)
    cost=[];data=[]
    with np.load(here.parent/f'861/raw{k}.npz') as old:
        for j in range(3):
            w,u=[np.stack([old[a][2],old[b][7*j+2]]) for a,b in [('init','fast'),('slow','upper')]]
            d=runpair(x[j],m[j],p[j],w,u)
            np.savez(here/f'raw{k}_{j}.npz',**d)
            for l in range(2):
                for pred,msg,y in [('P','MF',x[j,:,l].reshape(-1,12)),('S','MS',x[j,:,l].mean(1))]:
                    ix=np.arange(len(y)//2,len(y))
                    e=((d[pred][ix,l]-y[ix,None])**2).mean(2)
                    def ex(i):
                        return dict(i=i,truth=y[i],pred=d[pred][i,l],msg=d[msg][i,l],p=p[j],side=l)
                    cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([862,1]).integers(0,12,(50000,12))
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
