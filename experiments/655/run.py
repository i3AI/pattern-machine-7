from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r654.switch import batch,start
from concurrent.futures import ProcessPoolExecutor
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[48*N:60*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[1004:1255]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def stream(k):
    x=source()[:,k].copy();src=(np.arange(len(x))//N+k)%2
    r=np.random.default_rng([655,k]);o=np.zeros(len(x),int);age=np.zeros(len(x),int)
    for a in range(0,len(x),N):
        i=a;j=r.integers(2)
        while i<a+N:
            end=min(a+N,i+2*r.integers(48,241))
            if j:x[i:end]=x[i:end].reshape(2,-1,4).transpose(1,0,2).reshape(-1,4)
            o[i:end]=j;age[i:end]=np.arange(end-i)
            i=end;j=1-j
    return x,src,o,age
from pm7.integrated.r655.slow import Slow,inputs,choose,fit
def run(k):
    x,src,o,age=stream(k);b=start();lo=b['banks'][0];hi=[Slow() for _ in range(3)]
    ids=[];trace=[];scores=[];cases={};queue={}
    for n,t in enumerate(range(4,len(x)-9,10)):
        if n>=32 and n%4==0 and t+169<len(x):
            r=[m.issue(v) for m,v in zip(hi,inputs(ids,x,t))]
            w=fit(lo.S[:,1]);valid=lo.age>=0;i=lo.i;w[~valid]=w[i]
            e=((lastX@w-lastY)**2).mean((1,2))
            values=np.stack([r[0][1][r[0][2]],np.zeros(6),r[0][1][7],r[1][1][r[1][2]],r[2][1][r[2][2]],-e,r[1][1][7],r[2][1][7]])
            queue[n+16]=(r,w,valid,i,values,choose(values,valid,i))
        u=np.arange(t,t+8)
        X=np.stack([np.column_stack([np.ones(8)]+[x[u+j] for j in js]) for js in [(-4,-3,-2,-1),(-2,-1,1,2)]])
        y=x[u];ids.append(int(lo.i));lastX=X[1];lastY=y
        # Only the Switch bank is needed. No source or order inputs.
        c=b['candidate'];S=X.transpose(0,2,1)@np.concatenate([X,np.broadcast_to(y,(2,8,4))],2)
        p=X[0]@fit(np.concatenate([lo.S[:,0],c[None,0]]))
        lo.finish(n,X,y,p,c,n>=8,S)
        b['buffer'][n%8]=S
        if n%8==7:b['candidate']=b['buffer'].sum(0)
        if n not in queue:continue
        rec,W,ok,i,v,j=queue.pop(n)
        pred=X[1]@W;loss=((pred-y)**2).mean((1,2));target=10*(loss[i]-loss)
        j=np.r_[j,choose(-loss[None],ok,i)]
        for m,a in zip(hi,rec):m.update(a,target)
        trace.append([t,i,*j,*[int(a[2]) for a in rec]])
        scores.append(loss[j])
        if 1024<=t%N<=N-10:
            d=loss[j[0]]-loss[i];l=t//N
            if l not in cases or d>cases[l][0]:
                item=dict(t=t,idx=j,valid=ok,x=np.stack([a[0] for a in rec]),v=v,target=target,q=X[1],y=y,pred=pred,weights=W)
                cases[l]=(d,item if l not in cases else cases[l][1],item)
    H=np.stack(scores);t=np.array(trace)[:,0]
    mask=(t%N>=1024)&(t%N<=N-10)
    diff=o[t-160]!=o[t]
    cost=np.stack([H[mask&(src[t]==j)&a].mean(0) for a in (t>=0,t>=2*N,diff,~diff) for j in range(2)])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,1],trace=trace,samples=[a for l in range(4) for a in cases[l][1:]]),H
def stats(rows):
    idx=np.random.default_rng([655,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

