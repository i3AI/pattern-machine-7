from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r653.bank import Bank,fit,pairs,stats as moments
from concurrent.futures import ProcessPoolExecutor
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[24*N:36*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[502:753]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def stream(k):
    X=source()[:,k].reshape(192,128,4).copy()
    r=np.random.default_rng([653,k]);src=(np.arange(192)//48+k)%2
    order=(r.integers(2,size=(4,1))+np.cumsum(r.random((4,48))<.20,1)).flatten()%2
    X[order==1]=X[order==1].reshape(-1,2,64,4).transpose(0,2,1,3).reshape(-1,128,4)
    return X,src,order
def run(k):
    X,src,order=stream(k);banks=[Bank() for _ in range(6)]
    H=[];trace=[];samples={}
    for t,b in enumerate(X):
        x,y=pairs(b[:64]);q,z=pairs(b[64:])
        decides=[m.pick(t,x,y,j) for m,j in zip(banks,[-1,-2,t%6,0,src[t],2*src[t]+order[t]])]
        S=moments(x,y)
        W=fit(np.stack([m.S[i] for m,(i,_) in zip(banks,decides)]+[banks[0].tmp,S]))
        pred=(q@W).transpose(1,0,2,3)
        e=((pred-z)**2).mean((2,3));H.append(e);trace.append(decides)
        if t%48>=8:
            j=t//48;diff=e[1,0]-e[1,4]
            if j not in samples or diff>samples[j][0]:
                item=dict(t=t,q=q[:,0],y=z[0],pred=pred[:,:,0],support=x[0,0],answer=y[0],chosen=decides)
                samples[j]=(diff,item if j not in samples else samples[j][1],item)
        S+=moments(q,z)
        for m,(i,_) in zip(banks,decides):m.write(t,i,S)
    H=np.array(H);t=np.arange(192);valid=t%48>=8
    change=order!=np.roll(order,1)
    cost=np.vstack([H[valid&(src==a)&v].mean(0) for v in (t>=0,t>=96,order==0,order==1,change,~change) for a in range(2)])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,4],trace=trace,src=src,order=order,samples=[v for j in range(4) for v in samples[j][1:]]),H
def stats(rows):
    idx=np.random.default_rng([653,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

