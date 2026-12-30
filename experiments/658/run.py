from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r657.relay import View,Edge,message,rows,transfer
from pm7.integrated.r658.choose import Links
from concurrent.futures import ProcessPoolExecutor
def stream(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes()[(12+k)*9216:(13+k)*9216],np.uint8)).reshape(6144,4,3)-.5
    img=pix[k,np.random.default_rng([651,k]).permutation(3072)[1883:2260]].ravel()[:6144*12].reshape(6144,4,3)/255-.5
    a,b=bits,img
    return np.vstack([a[:3072],b[:3072],a[3072:],b[3072:]]).transpose(0,2,1)
def expose(x):
    V=[View() for _ in range(3)]
    M=np.zeros((4,19,3,128,25));Y=np.zeros((4,512,4))
    for j in range(4):
        for n in range(304):
            t=j*3072+4+10*n;test=224<=n<288
            s=2*(j//2 if test else n//16%2)
            visible=[s] if test else [s,1]
            for a in visible:
                M[j,n//16,a,n%16*8:n%16*8+8]=message(x[t:t+8,a],V[a].m.i)
                if not n or a in prev:V[a].learn(*rows(x[:,a],t))
            if test:Y[j,(n-224)*8:(n-223)*8]=x[t:t+8,2-s]
            prev=visible
    return M,Y
def layout(k):
    rng=np.random.default_rng([658,k]);p=rng.permutation(12);h=int(np.where(p==k)[0][0])
    return p,h,[rng.permutation(np.r_[h,np.delete(np.arange(12),h)[:2]]),np.arange(12)]
def run(k,M,Y):
    p,h,options=layout(k);L=[Links(),Links()]
    H=[];samples=[];routes=[]
    for j in range(4):
        for b in range(19):
            if 14<=b<18:
                if b!=14:continue
                a=j//2;E=L[a];D=L[1-a]
                x=M[k,j,14:18,2*a].reshape(512,25)
                mid=x@E.W[0];path=mid@D.W[1,:,:,1:5]
                gain=E.reliability(0)+D.reliability(1);corr=E.corr()+D.corr()
                truth=Y[k,j];Z=[];obs=[]
                for subset in options:
                    picks=[subset[gain[subset].argmax()],subset[corr[subset].argmax()],-1,subset[0],h,-2]
                    preds=np.stack([path[i] if i>=0 else path[subset].mean(0) if i==-1 else np.tile(D.mean(),(512,1)) for i in picks])
                    Z.append(((preds-truth)**2).mean(-1));obs.append(preds)
                H.append(Z);routes.append(dict(gain=gain,corr=corr))
                for i in [0,int(np.argmax(Z[1][0]-Z[1][4]))]:
                    samples.append(dict(i=i,x=x[i],mid=mid[:,i],paths=path[:,i],pred=np.stack(obs)[:,:,i],target=truth[i]))
            else:
                a=b%2;L[a].add(M[k,j,b,2*a],M[p,j,b,1])
    H=np.array(H)
    cost=np.vstack([H[list(visits)].mean((0,3)) for visits in ([0,2],[1,3],[0],[1],[2],[3])])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,3],h=h,options=options,routes=routes,samples=samples),H
def stats(rows):
    idx=np.random.default_rng([658,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:arrays=list(pool.map(expose,[stream(k) for k in range(12)]))
    M,Y=map(np.stack,zip(*arrays))
    rows,scores=zip(*(run(k,M,Y) for k in range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

