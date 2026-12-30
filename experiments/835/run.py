import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r835.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    ink=np.packbits(digits(k)[:,:,3:11].reshape(-1,8)[:8192]>=.5,axis=1)
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,8192,36864*k+24576)
    return np.stack([ink.reshape(8,1024),code.reshape(8,1024)],1).ravel()
def extension(k):
    ink=np.packbits(digits(k)[:,:,3:11].reshape(-1,8)[8192:12288]>=.5,axis=1)
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,4096,36864*k+32768)
    return np.stack([ink.reshape(8,512),code.reshape(8,512)],1).ravel()
def run(k):
    old=stream(k);y=extension(k)
    idx=np.flatnonzero((np.arange(len(y))%512>=2)&(np.arange(len(y))%512<488))
    ids=np.r_[np.arange(15359,16383),len(old)+idx]
    seq=np.r_[old,y]
    X=np.column_stack([seq[ids-1],seq[ids]])
    C,T,prior=encode(old,X)
    original=np.load(here.parent/f'834/raw{k}.npy')[-1024:]
    assert np.array_equal(C[4096:5120,1],original[:,9])
    assert np.allclose(decoder(C[:,1],T,prior)[C[4096:5120,1],old[15360:]],original[:,4])
    C=np.vstack([C[:4096],C[5120:]])
    truth=(y[idx[:,None]+np.arange(9,25)]==y[idx,None]).any(1)
    rng=np.random.default_rng([835,k])
    selected=np.concatenate([rng.choice(np.flatnonzero(idx//512==b),64,replace=False) for b in range(4)])
    tables,rec=decode(C,T,prior,selected,truth[selected])
    prob=np.column_stack([h[z,y[idx+1]] for h,z in tables])
    np.savez(here/f'raw{k}.npz',C=C,rec=rec,prob=prob,selected=selected,idx=idx)
    cost=[];data=[]
    def ex(i):
        j=idx[i]
        return dict(i=j,x=y[j-1:j+1],truth=truth[i],future=y[j+9:j+25],now=y[j+1],pred=rec[i],code=C[4096+i],dist=np.stack([h[z[i]] for h,z in tables]))
    for j in (0,1):
        test=np.flatnonzero((idx>=2048)&(idx//512%2==j))
        for loss in [np.square(rec-truth[:,None]),-np.log2(prob)]:
            cost.append(loss[test].mean(0));data.append([ex(test[0]),ex(test[loss[test,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([835,1]).integers(0,12,(50000,12))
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
