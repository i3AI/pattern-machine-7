import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r772.unit import Unit
names=['Future','Evidence','Mean','Last','Flat']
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
    x,ids=source(k);models=[Unit(s) for s in names];P=[];Z=[]
    for t in range(0,len(x),64):
        p,z=zip(*(u.block(x[t:t+64]) for u in models))
        P.append(np.stack([np.vstack(a) for a in p],1))
        Z.append(np.stack([np.vstack(a) for a in z[:4]],1))
    P=np.stack(P);Z=np.stack(Z)
    for key,val in [('pred',P),('messages',Z),('ids',ids)]:np.save(here/f'{key}{k}.npy',val)
    data=[];scores=[]
    for d in [2,4,8,16,32]:
        a=64-128//d;p=P[:,a:a+64//d].reshape(-1,5,16);y=x.reshape(-1,d,16).mean(1)
        for phase in range(5):
            I=np.arange(phase*4480//d,(phase+1)*4480//d-1)
            e=((p[I]-y[I+1,None])**2).mean(2);scores.append(e.mean(0))
            def ex(i):
                t=I[i]
                return dict(t=int((t+1)*d-1),d=d,x=x[t*d:t*d+d],pred=p[t],true=y[t+1])
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([772,1]).integers(0,12,(50000,12))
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
