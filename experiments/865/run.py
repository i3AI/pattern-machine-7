import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r865.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample865(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[:8192],bits('434/code.txt',36865*k,8192),bits('618/corpus.txt',36865*k,8192)]).reshape(3,1024,8,12)
    return z.reshape(3,2,512,8,12).transpose(1,0,2,3,4).reshape(-1,8,12)
def run(k):
    x=sample865(k);d=stream(x)
    np.savez(here/f'raw{k}.npz',**d)
    cost=[];data=[]
    for mode in [0,1]:
        ids=list(range(mode*6,mode*6+6))+[12]
        for start in [1536,1920,384]:
            for j in range(3):
                i=start+j*512
                for key,y in [('P',x),('S',x.mean(1))]:
                    p=d[key][i:i+128,ids].reshape(128,7,-1)
                    truth=y[i:i+128].reshape(128,-1)
                    e=((p-truth[:,None])**2).mean(2)
                    def ex(t):
                        h=i+t
                        return dict(i=h,pred=p[t],truth=truth[t],history=x[h-1,-2:],prior=x[h-2:h].mean(1),messages=d['P'][h-2:h,ids].mean(2),slow=d['S'][h,ids])
                    cost.append(e.mean(0));data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([865,1]).integers(0,12,(50000,12))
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
