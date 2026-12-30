import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r832.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    r=np.random.default_rng([832,k]);perm=r.permutation(12)
    images=digits(k)[2560:,1:13,1:13].reshape(-1,12)
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,9216,k*36864+9216)).reshape(-1,12)
    pos=[0,0];frames=[];rows=[]
    for h in range(4):
        for u,n in zip(r.permutation(4),r.permutation([480,576,672,576])):
            j=u//2
            f=[images,bits][j][pos[j]:pos[j]+n];pos[j]+=n
            frames.append(f[::-1] if u%2 else f)
            rows.extend([[h,j,u%2,i,n] for i in range(n)])
    return np.vstack(frames)[:,perm],perm,np.array(rows)
def run(k):
    y,perm,info=stream(k);D=bank(y,perm)
    np.savez(here/f'raw{k}.npz',**D)
    c,src,rev,age,n=info[3072:].T
    err=np.square(D['P'][:-4]-y[3076:,None]).mean(2)
    cost=[];data=[]
    def ex(i):
        t=i+3072
        return dict(i=t,x=y[t-2:t+1],truth=y[t+4],pred=D['P'][i],edge=fixed(12,perm),
            **{z:D[z][i] for z in ['one','four','W','score','target','short','raw']})
    for j in (0,1):
        for extra in [age>=0,age<64,rev==1]:
            idx=np.flatnonzero((src==j)&(c>=2)&(age+4<n)&extra)
            cost.append(err[idx].mean(0));data.append([ex(idx[0]),ex(idx[err[idx,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([832,1]).integers(0,12,(50000,12))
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
