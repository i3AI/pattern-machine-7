import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r769.unit import Attention,step as earlier
from pm7.integrated.r780.unit import Scheduler
import copy
names=['Forecast','History','Recent','Near','Shift','Random','One','Two','Four','Oracle']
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
def suffix(f,x,k):
    s=Scheduler(k);hist=[]
    for t in range(0,len(x),64):
        X=x[t:t+64];o=np.arange(3,64,8)
        p,_=f.actor.block(X)
        P=np.stack([z[o//(2**j)] for j,z in enumerate(p)],1)
        E,A,design=s.decide(P,X[o])
        Y=X[o[:,None]+[1,2,4]]
        loss=((Y-P)**2).mean(2)
        s.learn(design,loss)
        A=np.column_stack([A,loss.argmax(1)])
        cost=(loss.sum(1,keepdims=True)-np.take_along_axis(loss,A,axis=1))/2
        hist.append((P,E,A,Y,loss,cost))
    return [np.concatenate(a) for a in zip(*hist)]
def run(k):
    f,x,q,prefix=stream(k)
    for j,v in enumerate(prefix):np.save(here/f'prefix{j}_{k}.npy',v)
    P,E,A,Y,L,C=suffix(f,x,k)
    for key,val in zip(['pred','est','choice','truth','loss','cost','x'],[P,E,A,Y,L,C,x]):np.save(here/f'{key}{k}.npy',val)
    scores=[];data=[];raw=[]
    for lo,hi in [(0,1024),(1024,1280),(512,1024)]:
        scores.append(C[lo:hi].mean(0));raw.append(L[lo:hi].mean(0))
        def ex(a):
            t=8*a+3
            return dict(t=int(t+28160),x=x[max(0,t-5):t+1],pred=P[a],true=Y[a],est=E[a],choices=A[a],loss=L[a],cost=C[a])
        data.append([ex(lo),ex(lo+C[lo:hi,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,raw=raw,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([780,1]).integers(0,12,(50000,12))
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
