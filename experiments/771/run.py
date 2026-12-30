import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r769.unit import Attention,step as earlier
from pm7.integrated.r771.unit import step
import copy
names=['Across','Near','Uncertain','Cover','Random']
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
def stream(k):
    f,x,q=start(k);prefix=[]
    for i in range(0,len(x),64):
        prefix.append(earlier(f,x[i:i+64],q[i//4:i//4+16],'Goal'))
    txt=(here.parent/'434/code.txt').read_bytes()[16384*k:16384*(k+1)]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(8192,16)
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[2920:]
    ink=np.pad(pix[k,idx].reshape(-1,14)[:2048]/255,((0,0),(1,1)))
    return f,np.vstack([bits,ink]),np.random.default_rng([770,k]).random((2560,16)).argsort(1),[np.concatenate(a) for a in zip(*prefix)]
def life(f,x,order,name):
    a=copy.deepcopy(f)
    return [np.concatenate(y) for y in zip(*(step(a,x[i:i+64],order[i//8:i//8+8],name) for i in range(0,len(x),64)))]
def run(k):
    f,x,_,prefix=stream(k)
    for j,v in enumerate(prefix):np.save(here/f'prefix{j}_{k}.npy',v)
    order=np.random.default_rng([771,k,1]).random((1280,16)).argsort(1)
    A,P,H,S,L=[np.stack(v,1) for v in zip(*(life(f,x,order,s) for s in names))]
    q=np.random.default_rng([771,k]).random((1280,3,16)).argsort(2)
    for key,val in [('actions',A),('pred',P),('history',H),('state',S),('prior',L),('x',x),('q',q)]:
        np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[]
    y=np.stack([x[t::8] for t in (4,5,7)],1)
    def diff(v):
        b=np.take_along_axis(v,q[:,None],axis=3)
        return b[:,:,:,::2]-b[:,:,:,1::2]
    D=diff(P);T=diff(y[:,None])
    for lo,hi in [(0,1024),(1024,1280)]:
        for e in [((D-T)**2).mean((2,3)),(np.abs(T)*((D>=0)!=(T>=0))).mean((2,3)),*(((P-y[:,None])**2).mean(3).transpose(2,0,1))]:
            scores.append(e[lo:hi].mean(0))
            def ex(a):
                t=8*a+3
                return dict(t=int(t+28160),x=x[t-3:t+5],pred=P[a],true=y[a],q=q[a],choice=A[a],history=H[a])
            data.append([ex(lo),ex(lo+e[lo:hi,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([771,1]).integers(0,12,(50000,12))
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
