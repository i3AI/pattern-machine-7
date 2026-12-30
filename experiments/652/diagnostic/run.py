from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r652.circuit import Circuit,features,hist,mix
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[12*N:24*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[251:502]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def run():
    X=source();r=np.random.default_rng(652);C=[Circuit(r),Circuit(r)]
    x=features((24,));H=[];A=[];samples=[{} for _ in range(12)]
    for t,v in enumerate(X):
        hist(x,v)
        for c in C:c.observe(t,v)
        if t%3!=2:continue
        src=np.arange(24)%2;src[:12]^=(t//N)%2
        rec=[c.issue(t,h,x,src) for c,h in zip(C,(1,8))]
        y=np.stack([mix(z) for z in rec]).transpose(0,2,1,3)
        a=np.stack([z[2] for z in rec]).transpose(0,2,1,3)
        target=X[np.minimum([t+1,t+8],len(X)-1)]
        e=((y-target[:,:,None])**2).mean(-1)
        H.append(e);A.append(a[:,:,:3])
        if 768<=t%N<N-8:
            for k in range(24 if t//N==1 else 12):
                j=t//N if k<12 else 4;diff=e[1,k,0]-e[1,k,1];d=samples[k%12]
                if j not in d or diff>d[j][0]:
                    item=dict(t=t,x=x[k].copy(),target=target[:,k],pred=y[:,k],weights=a[:,k],parts=np.stack([z[1][:,k] for z in rec]),upper=[dict(x=c.old[0][:,k],parts=c.old[1][:,k],weights=c.old[2][:,k],forecast=mix(c.old)[:,k],block=c.count//8) for c in C])
                    d[j]=(diff,item if j not in d else d[j][1],item)
    H=np.array(H);A=np.array(A);np.save(here/'scores.npy',H);np.save(here/'weights.npy',A)
    t=np.arange(2,4*N,3);rows=[]
    for k in range(12):
        def cost(j,b):
            return H[(t>=j*N+768)&(t<(j+1)*N-8),:,b].mean(0)
        a,b,c,d=[cost(j,k) for j in [k%2,1-k%2,2+k%2,3-k%2]]
        score=np.vstack([(a+c)/2,(b+d)/2,c,d,cost(2,k),cost(1,k+12),a,b])
        rows.append(dict(k=k,cost=score,win=score[:,0]<score[:,1],samples=[v for j in range(5) for v in samples[k][j][1:]]))
    return rows
def stats(rows):
    idx=np.random.default_rng([652,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    rows=run()
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

