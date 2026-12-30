import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r838.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[8192:12288]
    code=bits('434/code.txt',36864*k+12288,4096)
    prose=bits('618/corpus.txt',16384*k,3072)
    x=np.vstack([z[j:j+1536] for j in (0,1536) for z in [ink,code,prose]])
    mask=np.random.default_rng([838,k]).random(x.shape).argsort(1).argsort(1)>=6
    mask[3::4]=True
    probes=[];targets=[]
    for i in (3072,3584):
        probes.append([np.column_stack([z[i-2:i+510]-.5,z[i-1:i+511]-.5,np.ones(512)]) for z in (ink,code)])
        targets.append([z[i:i+512] for z in (ink,code)])
    return x,mask,np.array(probes),np.array(targets)

def cases(y,m,X,Y,D):
    rows=[]
    for j in (0,1):
        for subset in [[0,1],[0],[1]]:
            rows.append((X[subset,j].reshape(-1,25),D['test'][subset,j].reshape(-1,6,12),Y[subset,j].reshape(-1,12)))
    for j in range(3):
        for phase in [np.arange(1024,1536),np.arange(128)]:
            idx=np.concatenate([phase+j*1536+a for a in [0,4608]])
            rows.append((D['Q'][idx],D['P'][idx],y[idx]))
    return rows
def run(k):
    y,m,X,Y=stream(k)
    with np.load(here.parent/f'837/raw{k}.npz') as z:base=restore(z)
    D={h:np.array(v) for h,v in life(base,y,m,X,k).items()}
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    for x,P,t in cases(y,m,X,Y,D):
        err=np.square(P-t[:,None]).mean(2)
        cost.append(err.mean(0))
        data.append([dict(i=b,x=x[b],pred=P[b],truth=t[b]) for b in [0,err[:,0].argmax()]])
    cost=np.stack(cost)
    example=D['logs'][100]
    ids=example[1:9].astype(int)
    return dict(k=k,cost=cost,data=data,log=example,mem=D['obs'][ids],mask=m[ids],win=cost[:,0]<cost[:,4]),cost
def stats(a):
    idx=np.random.default_rng([838,1]).integers(0,12,(50000,12))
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
