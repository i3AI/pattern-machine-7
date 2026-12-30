import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r766.unit import Unit
names=['Joint','Local','Shift','Fixed','Flat','Reference']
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
    x,ids=source(k);models=[Unit(s,k) for s in names];P=[[],[],[]];hist=[]
    for t in range(0,len(x),64):
        out,state=zip(*(u.block(x[t:t+64]) for u in models))
        hist.append(np.stack([np.vstack(s) for s in state[:4]]))
        for j in range(3):P[j].append(np.stack([o[j] for o in out],1))
    for key,val in [('state',hist),('x',x),('ids',ids)]:np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[]
    for j in [2,1,0]:
        p=np.vstack(P[j]);d=2**j
        np.save(here/f'p{j}_{k}.npy',p)
        for phase in list(range(5))+([2,4] if j==2 else []):
            start=phase*4480//d;length=(512 if j==2 and len(scores)>=5 else 4480)//d
            I=np.arange(start,start+length-1)
            y=x[(I+2)*d-1]
            e=((p[I]-y[:,None])**2).mean(-1);scores.append(e.mean(0))
            def ex(i):
                t=(I[i]+1)*d-1
                return dict(t=int(t),d=d,x=x[max(0,t-2*d+1):t+1],pred=p[I[i]],true=y[i],block=int(t//64))
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([766,1]).integers(0,12,(50000,12))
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
