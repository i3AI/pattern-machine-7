import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r785.unit import Reader,Controls,decide
names=['Site','First','Latest','Mean','Flat']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def run(k):
    x,ids=source(k);u=Reader();c=Controls()
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    rng=np.random.default_rng([785,k])
    W=np.array([[1 if i in (a,b) else -1 for i in range(4)] for a in range(4) for b in range(a+1,4)])*.5
    p=[];actions=[];logs=[[] for _ in range(15)]
    for t in range(0,len(x),64):
        q=perm[t:t+64]
        a=u.act(q,'Random' if t//64%4==0 else 'Goal')
        values=x[t+np.arange(64)[:,None],a]
        p.append(u.infer(q,a,values));actions.append(a)
        flat,latest,mean=c.step(a,values)
        if t%4480<2240:continue
        I=np.arange(3,60,4)
        for j,h in enumerate([1,2,4]):
            Q=q[I+h,:4];w=W[rng.random((len(I),6)).argsort(1)[:,:4]]
            f=np.stack([u.v[I+h,:,j],np.zeros_like(mean[I]),latest[I],mean[I],flat[I,j]],1)
            f=np.take_along_axis(f,Q[:,None,:],2)
            payoff,pick=decide(f,w)
            y=x[t+I[:,None]+h,Q]
            actual=(w@y[...,None])[...,0]
            loss=actual.max(1)[:,None]-np.take_along_axis(actual,pick,1)
            logs[t//4480*3+j].append(np.column_stack([t+I,Q,w.reshape(-1,16),f.reshape(-1,20),pick,y,loss]))
    p=np.vstack(p);a=np.vstack(actions);raw=np.stack([np.vstack(r) for r in logs])
    for label,val in [('p',p),('a',a),('raw',raw)]:np.save(here/f'{label}{k}.npy',val)
    cost=raw[:,:,-5:].mean(1);data=[]
    for r in raw:
        def ex(z):
            t=int(z[0]);A=a[t-1:t+1]
            return dict(t=t,q=z[1:5],w=z[5:21].reshape(4,4),f=z[21:41].reshape(5,4),pick=z[41:46],y=z[46:50],a=A,x=x[np.arange(t-1,t+1)[:,None],A])
        data.append([ex(r[0]),ex(r[r[:,-5].argmax()])])
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([785,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
