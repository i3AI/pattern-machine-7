import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r769.unit import Attention,step
import copy
names=['Goal','Other','Random','Sensory','Frozen','Told']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    tail=np.random.default_rng([750,k]).permutation(3072)[2640:2920]
    extra=np.pad(pix[k,tail].reshape(2,1960,14)/255,((0,0),(0,0),(1,1)))
    start=346112+3920*k
    raw=(here.parent/'618/corpus.txt').read_bytes()[start:start+3840]
    end=np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1920,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2],extra[0,:1920],end,extra[1,:1920]]),np.array(data['indices'])[k,np.r_[idx,tail]]
def start(k):
    x,ids=source(k);f=Attention();t=np.arange(7,len(x),4)
    ix=np.random.default_rng([764,k]).random((len(t),16)).argsort(1)
    q=np.random.default_rng([768,k]).random((1440,16)).argsort(1)
    X=np.column_stack([x[t[:,None]-np.arange(1,7)].reshape(len(t),96),np.ones(len(t))])
    for i in range(0,22400,64):
        b=(t>=i)&(t<i+64);v=f.block(x[i:i+64],ix[b])
        f.observe(v,X[b],x[t[b]],ix[b])
    return f,x[22400:],q
def life(f,x,q,name):
    a=copy.deepcopy(f)
    return [np.concatenate(y) for y in zip(*(step(a,x[i:i+64],q[i//4:i//4+16],name) for i in range(0,len(x),64)))]
def run(k):
    f,x,q=start(k)
    A,P,B,N,H,V,L=[np.stack(v,1) for v in zip(*(life(f,x,q,s) for s in names))]
    for key,val in [('actions',A),('pred',P),('before',B),('next',N),('history',H),('votes',V),('prior',L),('x',x),('q',q)]:
        np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[]
    for phase in [0,1,2,3]:
        I=np.flatnonzero(np.arange(720)//240==phase) if phase<3 else np.r_[:240,480:720]
        for output,y in [(P,np.take_along_axis(x[3::8],q[::2,:4],1)),(B,x[7::8]),(N,x[4::8])]:
            e=((output[I]-y[I,None])**2).mean(2);scores.append(e.mean(0))
            def ex(i):
                a=I[i];t=8*a+3
                return dict(t=int(t+22400),x=x[t-3:t+5],pred=output[a],true=y[a],q=q[2*a],choice=A[a],history=H[a],past=H[a-1] if a else None)
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([769,1]).integers(0,12,(50000,12))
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
