import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r792.unit import Observer
names=['Context','Raw','Scalar','Last','Shift']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def config(k):
    r=np.random.default_rng([791,k])
    return r.permutation(16),r.random((280,64,16)).argsort(2)[:,:,:8],r.random((2,896,16)).argsort(2)
def warm(k):
    return np.random.default_rng([792,k]).random((2,896,16)).argsort(2)[:,:,:4]
def run(k):
    x,ids=source(k);_,opt,q=config(k);W=warm(k)
    units=[Observer(m) for m in names];logs=[];ix=np.arange(64)[:,None]
    for j in range(5):
        for t in range(4480*j,4480*j+3584,64):
            a=opt[56*j+t%4480//64,:,:4];values=x[t+ix,a]
            for u in units:u.learn(a,values)
        for d in [[0,1],[1],[],[],[0,1]][j]:
            block=[]
            for h in range(64,896,128):
                t=d*4480+3584+h
                a0=W[d,h-64:h];val=x[t-64+ix,a0]
                block.append(np.stack([np.concatenate(u.test(q[d,h:h+64],lambda g:x[t+ix,g],a0,val),1) for u in units],1))
            logs.append(np.vstack(block))
    np.save(here/f'raw{k}.npy',logs)
    data=[];cost=[]
    for l,b in enumerate(logs):
        d=[0,1,1,0,1][l];I=np.arange(896).reshape(-1,128)[:,67:124:4].ravel()
        t=d*4480+3584+I;A=b[:,:,:4].astype(int)
        for j in range(2):
            Y=x[t[:,None]+4*j,q[d,I,:4]];p=b[:,:,4+j*4:8+j*4]
            e=((p-Y[:,None])**2).mean(2);cost.append(e.mean(0))
            def ex(i):
                return dict(ref=b[i,:,12:],t=t[i],q=q[d,I[i]],a=A[i],values=x[t[i],A[i]],pred=p[i],true=Y[i])
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([792,1]).integers(0,12,(50000,12))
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
