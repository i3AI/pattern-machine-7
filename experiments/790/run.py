import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r790.unit import joint, Unit,clear,moments,match,process
import copy
names=['Other','Other means','Unchanged','Known','Same','Joint']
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
    r=np.random.default_rng([790,k])
    return r.permutation(16),r.random((2048,16)).argsort(1)[:,:4],r.random((2,1024,16)).argsort(2)
def run(k):
    x,ids=source(k);u=Unit();ix=np.arange(64)[:,None];identity=np.arange(16)
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    data=[];cost=[];prefix=[];results=[];maps=[];old=[];new=[]
    w,C,q=config(k);z=x[8960:17920,w].reshape(2,4480,16)
    for j in range(2):
        acts=[]
        for t in range(4480*j,4480*(j+1),64):
            a,p=process(u,perm[t:t+64],lambda g:x[t+ix,g],t,identity)
            prefix.append(np.column_stack([a,p]));acts.append(a)
        A=np.vstack(acts)
        old.append(moments(A,x[4480*j+np.arange(4480)[:,None],A]))
        new.append(moments(C,z[j,np.arange(2048)[:,None],C]))
    graph,means=zip(*(match(o,n) for o,n in zip(old,new)))
    both=joint(old,new,graph)
    clear(u)
    for j in range(2):
        candidates=[graph[1-j],means[1-j],identity,w,graph[j],both]
        maps.append(candidates);answers=[];actions=[]
        for m in candidates:
            ac=[];pr=[]
            for t in range(0,1024,64):
                a,p=process(copy.deepcopy(u),q[j,t:t+64],lambda g:z[j,2048+t+ix,g],t,m)
                ac.append(a);pr.append(p)
            answers.append(np.vstack(pr));actions.append(np.vstack(ac))
        p=np.stack(answers,1);a=np.stack(actions,1);results.append(np.concatenate([a,p],2))
        y=z[j,2048+np.arange(1024)[:,None],q[j,:,:4]]
        e=((p-y[:,None])**2).mean(2)
        def ex(i):
            return dict(t=i,q=q[j,i],a=a[i],values=z[j,2048+i,a[i]],pred=p[i],true=y[i],mapping=np.stack(candidates))
        cost.append(e.mean(0));data.append([ex(0),ex(e[:,0].argmax())])
    for f,b in [('prefix',np.vstack(prefix)),('raw',results),('maps',maps)]:np.save(here/f'{f}{k}.npy',b)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([790,1]).integers(0,12,(50000,12))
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
