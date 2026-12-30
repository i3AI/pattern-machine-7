import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r839.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[12288:16384]
    code=bits('434/code.txt',36864*k+16896,4096)
    prose=bits('618/corpus.txt',16384*k+4608,4096)
    x=np.vstack([z[j:j+1024] for j in (0,1024,2048) for z in [ink,code,prose]])
    mask=np.random.default_rng([839,k]).random(x.shape).argsort(1).argsort(1)>=6
    mask[3::4]=True
    probes=np.array([[z[j-32:j+320] for z in [ink,code,prose]] for j in [3072,3392,3712]])
    return x,mask,probes

def run(k):
    y,m,probes=stream(k)
    with np.load(here.parent/f'838/raw{k}.npz') as z:
        D={h:np.array(v) for h,v in learn(z['W'][4],z['tail'],y,m,probes,k).items()}
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    def score(p,t,q,g,h):
        e=np.square(p-t[:,None]).mean(2)
        cost.append(e.mean(0))
        data.append([dict(i=i,pred=p[i],truth=t[i],x=q[i],context=g[i],history=h[i]) for i in [0,e[:,0].argmax()]])
    for j in range(3):
        seq=probes[:,j]
        h=np.stack([seq[:,i-32:i].reshape(3,2,16,12).mean(2)-.5 for i in range(32,352,16)],1)
        q=np.concatenate([seq[:,30:-2]-.5,seq[:,31:-1]-.5,np.ones((3,320,1))],2)
        score(D['test'][:,j].reshape(-1,6,12),seq[:,32:].reshape(-1,12),q.reshape(-1,25),D['ctx'][:,j].reshape(-1,6,13).repeat(16,0),h.reshape(-1,2,12).repeat(16,0))
    for j in range(3):
        for phase in [np.arange(512,1024),np.arange(128)]:
            i=np.concatenate([phase+j*1024+a for a in [0,3072,6144]])
            score(D['P'][i],y[i],D['Q'][i],D['G'][i//16],D['H'][i//16])
    for j in range(3):
        b=np.flatnonzero(np.arange(len(y)//16)//64%3==j)
        p=np.zeros((len(b),6,12));p[:,0]=D['A'][b];p[:,1]=D['H'][b,1]
        score(p,y.reshape(-1,16,12)[b].mean(1)-.5,D['Q'][b*16],D['G'][b],D['H'][b])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,4]),cost
def stats(a):
    idx=np.random.default_rng([839,1]).integers(0,12,(50000,12))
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
