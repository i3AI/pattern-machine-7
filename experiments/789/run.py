import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r789.unit import Unit,clear,moments,match,process
import copy
names=['Graph','Means','Unchanged','Known','Fresh']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def config(k,j):
    rng=np.random.default_rng([789,k,j])
    return rng.permutation(16),rng.random((2048,16)).argsort(1)[:,:4],rng.random((4480,16)).argsort(1)
def run(k):
    x,ids=source(k);u=Unit();ix=np.arange(64)[:,None];identity=np.arange(16)
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    data=[];cost=[];prefix=[];results=[];maps=[]
    for j in range(2):
        acts=[]
        for t in range(4480*j,4480*(j+1),64):
            a,p=process(u,perm[t:t+64],lambda g:x[t+ix,g],t,identity)
            prefix.append(np.column_stack([a,p]));acts.append(a)
        A=np.vstack(acts);old=moments(A,x[4480*j+np.arange(4480)[:,None],A])
        wiring,cal,q=config(k,j)
        z=x[4480*(j+2):4480*(j+3),wiring]
        for length in [512,2048]:
            C=cal[:length];obs=z[np.arange(length)[:,None],C]
            candidates=[*match(old,moments(C,obs)),identity,wiring,identity]
            maps.append(candidates);answers=[];actions=[]
            for h,m in enumerate(candidates):
                f=copy.deepcopy(u) if h!=4 else Unit();clear(f)
                for t in range(0,length,64):
                    process(f,q[t:t+64],lambda g:obs[t:t+64],t,m,C[t:t+64])
                ac=[];pr=[]
                for t in range(length,length+1024,64):
                    a,p=process(f,q[t:t+64],lambda g:z[t+ix,g],t,m)
                    ac.append(a);pr.append(p)
                answers.append(np.vstack(pr));actions.append(np.vstack(ac))
            p=np.stack(answers,1);a=np.stack(actions,1);results.append(np.concatenate([a,p],2))
            I=np.arange(length,length+1024)
            y=z[I[:,None],q[I,:4]]
            e=((p-y[:,None])**2).mean(2)
            def ex(i):
                t=I[i]
                return dict(t=t,q=q[t],a=a[i],values=z[t,a[i]],pred=p[i],true=y[i],mapping=np.stack(candidates))
            for low,high in [(0,256),(256,1024)]:
                cost.append(e[low:high].mean(0))
                data.append([ex(low),ex(low+e[low:high,0].argmax())])
    for f,b in [('prefix',np.vstack(prefix)),('raw',results),('maps',maps)]:np.save(here/f'{f}{k}.npy',b)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([789,1]).integers(0,12,(50000,12))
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
