import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r782.unit import Unit,read
names=['All','Decoy','Random','Fast','Sensory','Fast yoked','Sensory yoked']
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
    x,ids=source(k);u=Unit()
    perm=np.random.default_rng([782,k]).random(x.shape).argsort(1)
    mask=perm.argsort(1)<8;mask[7::8]=False
    allp=[];actions=[]
    for t in range(0,len(x),64):
        sl=slice(t,t+64);q=perm[t+7:t+64:8]
        a,b,C=u.block(x[sl]*mask[sl],mask[sl],q)
        values=x[np.arange(t+7,t+64,8)[:,None,None],a]
        allp.append(read(a,b,C,q,values));actions.append(a)
    p=np.vstack(allp);a=np.vstack(actions)
    np.save(here/f'p{k}.npy',p);np.save(here/f'a{k}.npy',a)
    data=[];cost=[]
    for l in range(5):
        I=np.arange(l*560+280,l*560+560)
        y=x[I[:,None]*8+7,perm[I*8+7,:4]]
        err=((p[I]-y[:,None])**2).mean(2)
        cost.append(err.mean(0))
        def ex(i):
            t=I[i]*8+7
            return dict(t=t,x=np.where(mask[t-7:t],x[t-7:t],-1),q=perm[t],a=a[I[i]],values=x[t,a[I[i]]],pred=p[I[i]],true=y[i])
        data.append([ex(0),ex(err[:,0].argmax())])
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([782,1]).integers(0,12,(50000,12))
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
