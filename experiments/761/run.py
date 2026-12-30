import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r761.unit import Unit,patch,lower
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[400:1424]
    return pix[k,idx]/255,np.array(data['indices'])[k,idx]
def run(k):
    x,ids=source(k);model=Unit()
    p,m,f=map(np.stack,zip(*(model.read(a,i<768) for i,a in enumerate(x))))
    y=np.stack([x[:,2:13],x[:,3:14]],2)
    losses=((p-y[:,:,:,None])**2).mean(-1)
    for key,v in [('pred',p),('maps',m),('fast',f),('ids',ids)]:
        np.save(here/f'{key}{k}.npy',v)
    scores=[];data=[]
    for start,end in [(768,1024),(0,64)]:
        for h in range(2):
            e=losses[start:end,:,h];scores.append(e.mean((0,1)))
            def ex(i,t):
                return dict(i=int(i+start),t=int(t),h=h,x=x[i+start],true=y[i+start,t,h],pred=p[i+start,t,h],fast=f[i+start,t],maps=m[i+start,t,h])
            data.append([ex(0,5),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,4]),cost
def stats(a):
    idx=np.random.default_rng([761,1]).integers(0,12,(50000,12))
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
