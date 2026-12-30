import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r833.unit import *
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
def mixed(k,perm):
    r=np.random.default_rng([833,k])
    g=np.stack([r.permutation(np.repeat(np.arange(4),3)) for _ in range(2)])[:,perm]
    group=np.repeat(g,96,axis=0)
    source=np.take_along_axis(r.integers(2,size=(192,4)),group,1)
    seen=r.random((192,12)).argsort(1).argsort(1)<6
    ink=digits(k)[:512,1:13,1:13].reshape(6144,12)
    code=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,9216,k*36864+18432)).reshape(-1,12)
    x=np.where(source[:,None],code[:,perm].reshape(192,32,12),ink[:,perm].reshape(192,32,12))
    return x,group,seen

def run(k):
    y,perm,info=stream(k)
    x,group,seen=mixed(k,perm)
    D=bank(np.vstack([y,x.reshape(-1,12)]),perm)
    prev=np.load(here.parent/f'832/raw{k}.npz')
    for key in ['one','four']:assert np.array_equal(D[key][:6144],prev[key])
    one,four=[D[key][6144:].reshape(192,32,16,12) for key in ['one','four']]
    msg=np.square(one[:,:15]-x[:,1:16,None]).mean(1).transpose(0,2,1)
    msg=(msg-msg.mean(2,keepdims=True))*seen[:,:,None]
    raw=np.stack([x[:,:16].mean(1),np.square(x[:,:16]).mean(1),seen],2)*seen[:,:,None]
    scores,edges=share(msg,raw,seen,perm)
    w=np.exp(-(scores-scores.min(3,keepdims=True))/.01)
    w/=w.sum(3,keepdims=True)
    P=np.einsum('cmjs,ctsj->ctmj',w,four[:,16:28])
    np.savez(here/f'raw{k}.npz',P=P,edges=edges,scores=scores,one=one,four=four,msg=msg,raw=raw)
    E=(P-x[:,20:,None])**2
    cost=[];data=[];gap=[]
    def ex(i,t,j):
        return dict(i=i,t=t,j=j,seen=seen[i],x=x[i,t+14:t+17],pred=P[i,t],truth=x[i,t+20],
            msg=msg[i],raw=raw[i],scores=scores[i,:,j],w=w[i,:,j],forecasts=four[i,t+16,:,j],edges=edges[i,j])
    for idx in [np.r_[48:96,144:192],np.arange(48,96),np.arange(144,192),np.arange(96,112)]:
        mask=~seen[idx]
        cost.append((E[idx]*mask[:,None,None]).sum((0,1,3))/(len(idx)*6*12))
        inside=(group[idx,:,None]==group[idx,None,:])&~np.eye(12,dtype=bool)
        outside=group[idx,:,None]!=group[idx,None,:]
        gap.append([edges[idx][a&mask[:,:,None]].mean() for a in [inside,outside]])
        b,t,j=np.unravel_index(np.argmax(np.where(mask[:,None],E[idx,:,0],-1)),(len(idx),12,12))
        data.append([ex(idx[0],0,np.flatnonzero(mask[0])[0]),ex(idx[b],t,j)])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,gap=gap,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([833,1]).integers(0,12,(50000,12))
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
