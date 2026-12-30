import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r783.unit import Unit
names=['Goal','Decoy','Random','Mix','Restart']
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
    x,ids=source(k);units=[Unit() for _ in names]
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    allp=[];actions=[]
    for t in range(0,len(x),64):
        if t%4480==0:units[-1]=Unit()
        q=perm[t:t+64];aa=[];pp=[]
        for name,u in zip(names,units):
            mode='Random' if name=='Mix' and t//64%4==0 else name
            a=u.act(q,mode);aa.append(a)
            pp.append(u.infer(q,a,x[t+np.arange(64)[:,None],a]))
        actions.append(np.stack(aa,1));allp.append(np.stack(pp,1))
    p=np.vstack(allp);a=np.vstack(actions)
    np.save(here/f'p{k}.npy',p);np.save(here/f'a{k}.npy',a)
    data=[];cost=[]
    for j,l in enumerate([0,1,2,3,4,2,3,4]):
        I=l*4480+(np.arange(2240,4480) if j<5 else np.arange(512))
        y=x[I[:,None],perm[I,:4]]
        err=((p[I]-y[:,None])**2).mean(2);cost.append(err.mean(0))
        def ex(i):
            t=I[i];recent=np.full((5,7,16),-1.)
            for s in range(7):
                z=t-7+s
                if z<0:continue
                for b in range(5):
                    if b!=4 or z>=l*4480:recent[b,s,a[z,b]]=x[z,a[z,b]]
            return dict(t=t,x=recent,q=perm[t],a=a[t],values=x[t,a[t]],pred=p[t],true=y[i])
        data.append([ex(0),ex(err[:,0].argmax())])
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([783,1]).integers(0,12,(50000,12))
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
