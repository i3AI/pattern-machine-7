from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r654.switch import batch,start
from concurrent.futures import ProcessPoolExecutor
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[36*N:48*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[753:1004]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def stream(k):
    x=source()[:,k].copy();src=(np.arange(len(x))//N+k)%2
    r=np.random.default_rng([654,k]);o=np.zeros(len(x),int);age=np.zeros(len(x),int)
    for a in range(0,len(x),N):
        i=a;j=r.integers(2)
        while i<a+N:
            end=min(a+N,i+2*r.integers(48,241))
            if j:x[i:end]=x[i:end].reshape(2,-1,4).transpose(1,0,2).reshape(-1,4)
            o[i:end]=j;age[i:end]=np.arange(end-i)
            i=end;j=1-j
    return x,src,o,age
def run(k):
    x,src,o,age=stream(k);t=np.arange(len(x))
    H=np.zeros((len(x),2,2,6));valid=np.zeros((len(x),2),bool)
    trace=[];samples={}
    for l,idx in enumerate([t,t[src==k%2]]):
        b=start();v=x[idx];tr=[]
        for n,a in enumerate(range(4,len(v)-9,10)):
            u=np.arange(a,a+8);p=idx[u]
            X=np.stack([np.column_stack([np.ones(8)]+[v[u+j] for j in js]) for js in [(-4,-3,-2,-1),(-2,-1,1,2)]])
            y=v[u];pred,z=batch(b,X,y,[np.zeros(8,int),src[p],src[p]*2+o[p]],n)
            e=((pred-y)**2).mean(-1).transpose(2,0,1)
            H[p,l]=e;valid[p,l]=True;tr.append(z)
            for h in [0,int(np.argmax(e[:,1,0]-e[:,1,3]))]:
                i=p[h];j=i//N if not l else 4
                if i%N<1024 or i%N>=N-2:continue
                diff=e[h,1,0]-e[h,1,3]
                if j not in samples or diff>samples[j][0]:
                    item=dict(t=int(i),n=n,q=X[:,h],y=y[h],pred=pred[:,:,h],chosen=z,src=int(src[i]),order=int(o[i]))
                    samples[j]=(diff,item if j not in samples else samples[j][1],item)
        trace.append(tr)
    ok=(t%N>=1024)&(t%N<N-2)&valid[:,0]
    a=[H[ok&(src==j)&cond,0].mean(0) for cond in [t>=0,t>=2*N,age<64,age>=64] for j in range(2)]
    common=ok&valid[:,1]&(t>=2*N)
    cost=np.vstack(a+[H[common,i].mean(0) for i in range(2)])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,1],trace=trace,samples=[v for j in range(5) for v in samples[j][1:]]),H
def stats(rows):
    idx=np.random.default_rng([654,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

