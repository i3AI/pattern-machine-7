from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r651.loop import Loop
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[:12*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[:251]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def run():
    X=source();u=Loop();H=[];samples=[{} for _ in range(12)];slots=[]
    for t,x in enumerate(X):
        out=u.observe(t,x)
        if out is None:continue
        U,y,F,slot=out
        target=X[np.minimum([t+1,t+8],len(X)-1)]
        e=((y-target[:,:,None])**2).mean(-1)
        H.append(e);slots.append(slot)
        if 768<=t%N<N-8:
            for k in range(12):
                j=t//N;diff=e[1,k,0]-e[1,k,5]
                if j not in samples[k] or diff>samples[k][j][0]:
                    a=dict(t=t,inputs=U[:,k],matrix=F[k],target=target[:,k],pred=y[:,k],slot=int(slot[k]))
                    samples[k][j]=(diff,a if j not in samples[k] else samples[k][j][1],a)
    H=np.array(H);slots=np.array(slots);np.save(here/'scores.npy',H);np.save(here/'slots.npy',slots)
    t=np.arange(2,4*N,3);rows=[]
    for k in range(12):
        def cost(j,b):
            return H[(t>=j*N+768)&(t<(j+1)*N-8),:,b].mean(0)
        a,b,c,d=[cost(j,k) for j in [k%2,1-k%2,2+k%2,3-k%2]]
        score=np.vstack([(a+c)/2,(b+d)/2,c,d,cost(2,k),cost(1,k+12),a,b])
        rows.append(dict(k=k,cost=score,win=score[:,0]<score[:,5],samples=[v for j in range(4) for v in samples[k][j][1:]]))
    return rows
def stats(rows):
    idx=np.random.default_rng([651,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    rows=run()
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

