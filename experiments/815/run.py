import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r815.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255
def layout(k):
    r=np.random.default_rng([815,k])
    train=r.permutation(2048);ix=np.sort(train[:1024]);iy=np.sort(train[1024:])
    test=r.permutation(1024)+2048
    for gap in [False,True]:
        cols=np.arange(144).reshape(12,12)
        order=np.stack([r.permutation((cols[:,j::3] if gap else cols[:,4*j:4*j+4]).flatten()) for j in range(3)])
        yield ix,iy,test,order
def run(k):
    image=digits(k)[:,1:13,1:13];X=image.reshape(-1,144)
    cost=[];data=[];parts=[]
    for l,(a,b,t,order) in enumerate(layout(k)):
        A,B,C=X[:,order].transpose(1,0,2)
        left=Pair(A[a],B[a]);right=Pair(B[b],C[b]);bad=Pair(A[a],np.roll(B[a],1,axis=0));joint=Pair(A[a],C[a])
        P=np.stack(chain(left,right,A[t])+[chain(bad,right,A[t])[0],np.broadcast_to(right.b,(1024,48)),joint.raw(A[t])],1)
        base=np.stack([right.b]*6+[joint.b])
        err,mse=loss(P,C[t],base)
        parts.append([loss(p.raw(x[t])[:,None],y[t],p.b)[0].mean() for p,x,y in [(left,A,B),(right,B,C)]])
        def ex(i):
            u=i//8*8
            return dict(i=i,order=order,x=A[t[i]],truth=C[t[i]],pred=P[i],options=C[t[u:u+8]],mean=base)
        data.extend([[ex(0),ex(np.argmax(np.where(err[:,0]>0,mse[:,0],-1)))],[ex(0),ex(mse[:,0].argmax())]])
        cost.extend([err.mean(0),mse.mean(0)])
        np.save(here/f'p{k}_{l}.npy',P)
    cost=np.stack(cost)
    return dict(k=k,data=data,parts=parts,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([815,1]).integers(0,12,(50000,12))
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
