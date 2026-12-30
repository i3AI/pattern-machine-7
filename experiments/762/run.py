import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r762.unit import Unit,inputs
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[np.r_[400:1168,1424:1680]]
    return pix[k,idx]/255,np.array(data['indices'])[k,idx]
def run(k):
    x,ids=source(k);model=Unit()
    practice=np.stack([model.read(a,True)[3] for a in x[:768]])
    np.save(here/f'practice{k}.npy',practice)
    np.save(here/f'ids{k}.npy',ids)
    scores=[];data=[]
    for j,v in enumerate([x[768:],x[768:].transpose(0,2,1)]):
        p,m,f,core=map(np.stack,zip(*(model.read(a,False) for a in v)))
        y=np.stack([v[:,2:13],v[:,3:14]],2)
        losses=((p-y[:,:,:,None])**2).mean(-1)
        for key,val in [('pred',p),('maps',m),('fast',f),('core',core)]:
            np.save(here/f'{key}{j}_{k}.npy',val)
        for h in range(2):
            e=losses[:,:,h];scores.append(e.mean((0,1)))
            def ex(i,t):
                return dict(i=int(i),t=int(t),h=h,x=v[i],true=y[i,t,h],pred=p[i,t,h],fast=f[i,t],maps=m[i,t,h])
            data.append([ex(0,5),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,3]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([762,1]).integers(0,12,(50000,12))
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
