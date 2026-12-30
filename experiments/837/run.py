import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r837.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[4096:8192]
    code=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,6144,k*36864+6144)).reshape(-1,12)
    y=np.stack([ink.reshape(4,1024,12),code.reshape(4,1024,12)],1).reshape(-1,12)
    mask=np.random.default_rng([837,k]).random(y.shape).argsort(1).argsort(1)>=6
    mask[3::4]=True
    return y,mask

def run(k):
    y,m=stream(k)
    with np.load(here.parent/f'836/raw{k}.npz') as z:a=restore(z)
    D=continuation(a,y,m)
    np.savez(here/f'raw{k}.npz',**D)
    return summarize(k,D,y,m)
def summarize(k,D,y,m):
    P,G,S=D['P'],D['G'],D['S']
    assert np.isfinite(P[:,[0,1,2,3,5]]).all()
    failure=int(np.flatnonzero(~np.isfinite(S[:,3]).all((1,2)))[0])
    failed_example=dict(q=D['Q'][8],x=D['Q'][:8].reshape(2,4,25).mean(1),forecast=S[2,3,0],target=D['T'][2,0],output=P[8,4],truth=y[8],mask=m[8])
    P=P[:,[0,1,2,3,5]]
    true=D['T']
    B=np.zeros((len(S),6,12,25));B[:,[0,2,3,4]]=S;B=B[:,[0,1,2,3,5]]
    cost=[];data=[]
    def ex(i,block):
        start=i//4*4
        return dict(i=i,block=block,x=np.where(m[i-11:i+1],y[i-11:i+1],-1),
            history=true[start//4-2:start//4,:,24],pred=B[i//4] if block else P[i],truth=true[i//4] if block else y[i],
            fast=D['F'][i],gain=G[i,:3],proposal=D['Z'][i,:3],mask=m[i],q=D['Q'][i],
            top=true[start//4-2:start//4],raw=D['Q'][start-8:start].reshape(2,4,25).mean(1))
    for visit,size in [(6,1024),(7,1024),(4,1024),(5,1024),(6,128),(7,128)]:
        idx=np.arange(visit*1024,visit*1024+size)
        for h in range(3):
            if h==2:
                t=idx[::4]
                e=np.square(B[t//4]-true[t//4,None]).mean((2,3))
            else:
                t=idx[(idx%4==3)==bool(h)]
                u=np.ones_like(m[t]) if h else ~m[t]
                e=(np.square(P[t]-y[t,None])*u[:,None]).sum(2)/u.sum(1)[:,None]
            cost.append(e.mean(0));data.append([ex(t[0],h==2),ex(t[e[:,0].argmax()],h==2)])
    cost=np.stack(cost)
    return dict(k=k,failure=failure,failed_example=failed_example,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([837,1]).integers(0,12,(50000,12))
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
