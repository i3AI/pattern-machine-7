import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r872.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample872(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    from itertools import permutations
    order=np.array(list(permutations(range(3)))[k%6])
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[:24576],bits('434/code.txt',36864*k,24576),bits('618/corpus.txt',36864*k,24576)])
    return z[order].reshape(3,3,256,32,12).transpose(1,0,2,3,4).reshape(-1,32,12),order
def run(k):
    x,order=sample872(k);d=stream(x)
    np.savez(here/f'raw{k}.npz',**d)
    cost=[];data=[];separate=[]
    for mode in range(2):
        ids=[mode*2,mode*2+1,4,5,6,7,8]
        for j in range(3):
            for n in [16,256]:
                ix=256*order.argsort()[j]+np.arange(n)+np.array([[0],[768]])
                pred=d['pred'][ix][:,:,ids];y=x[ix+768]
                e=((pred-y[:,:,None])**2).mean((3,4))
                cost.append(e.mean((0,1)));separate.append(e.mean(1))
                def ex(i,t):
                    h=ix[i,t]
                    return dict(i=h+768,x=x[h+767,-1],avg=x[h+767].mean(0),truth=y[i,t,0],pred=pred[i,t,:,0],choice=d['choice'][h,mode],code=d['c'][h+767],out=d['codes'][h,ids[:3]])
                data.append([ex(0,0),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,separate=separate,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([872,1]).integers(0,12,(50000,12))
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
