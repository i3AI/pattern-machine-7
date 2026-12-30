import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r777.unit import Native
names=['Relay','NoLeaf','NoRelay','Fixed','Mean','Short','Private','Dense']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
keys=['pred','centered','base','station','relay','reply','down']
def run(k):
    x,ids=source(k);net=Native(k)
    u=x.reshape(-1,4,4);y=u[:,k%4];X=np.delete(u,k%4,axis=1)
    p,C,b,z,a,h,g=[np.concatenate(v) for v in zip(*(net.step(X[i:i+64],y[i:i+64]) for i in range(0,len(x),64)))]
    for key,val in zip(keys,[p,C,b,z,a,h,g]):np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[]
    for phase,length in [(v,4480) for v in range(5)]+[(2,512),(4,512)]:
        I=phase*4480+np.arange(length-1)
        e=((p[I]-y[I+1,None])**2).mean(2)
        scores.append(e.mean(0))
        def ex(i):
            t=I[i]
            return dict(t=int(t),x=X[t],local=y[t],base=b[t],true=y[t+1],pred=p[t],z=z[t],a=a[t],reply=h[t],down=g[t])
        data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,6]),cost
def stats(a):
    idx=np.random.default_rng([777,1]).integers(0,12,(50000,12))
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
