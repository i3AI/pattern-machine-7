import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r787.unit import Route,P,Link,pairs,select,observe
names=['Outside','Local','Random','Shift','Exchange','Zero','Flat']
def world(k):
    r=np.random.default_rng([787,k]);i=r.integers(6,size=4);a=(i+r.integers(1,6,size=4))%6;j=r.integers(6)
    def seq(n,onset):
        x=r.choice([-1,1],(n,2,4,4))
        L=r.choice([-1,1],(n,2,4));U=r.choice([-1,1],(n,2,4))
        L[1:,1]=L[:-1,0]*np.where(r.random((n-1,4))<.06,-1,1)
        g,h=P[j];t=np.arange(onset+4,n)
        U[t,1,h]=U[t-4,0,g]*U[t-4,0,h]*U[t,1,g]*np.where(r.random(len(t))<.1,-1,1)
        for b in range(4):
            l,m=P[i[b]];x[:,:,b,m]=x[:,:,b,l]*L[:,:,b]
            l,m=P[a[b]]
            if m in P[i[b]]:l,m=m,l
            x[:,:,b,m]=x[:,:,b,l]*U[:,:,b]
        return x
    return i,a,j,seq(65536,8192),seq(4100,0)
def run(k):
    i,a,j,x,z=world(k);r=np.random.default_rng([787,k,1])
    q=j*36+6*a[P[j,0]]+a[P[j,1]]
    models=[Route(mode,k) for mode in names[:4]+['Flat']]
    short=Link((4,6))
    n=4096;idx=np.arange(n);b=r.integers(4,size=n)
    target=[np.stack([4*b+P[i[b],0],4*b+P[i[b],1]],1),np.tile((4*P[j,:,None]+P[a[P[j]]]).ravel(),(n,1))]
    for A in target:
        A[:]=np.take_along_axis(A,r.random(A.shape).argsort(1),1)
    test=r.random((n,4));data=[];cost=[];logs=[];state=[]
    for t in range(0,len(x),128):
        u=r.random((128,2,4))
        raw=observe(x[t:t+128],i,True,u)
        left,right=pairs(raw).transpose(1,0,2,3)
        short.add(left,right,1)
        for m in models:m.train(left,right)
        if t+128 not in (8192,16384,65536):continue
        preds=[m.decode() for m in models]
        state.append([np.r_[l,h] for l,h,_ in preds])
        for level,h in enumerate([1,4]):
            A=target[level];y=z[h:h+n,1].reshape(n,16)[idx[:,None],A]
            out=[];views=[]
            for l,g,c in preds:
                if not level:l=short.best()
                v=observe(z[:n,0],l,False,test);views.append(v)
                msg=select(pairs(v),l)
                if not level:
                    both=msg*short.coef()[np.arange(4),l]
                    pred=both[idx,b]*(l[b]==i[b])
                else:pred=pairs(msg)[:,g//36]*c*(g==q)
                out.append(pred)
            ix=(idx+n//2)%n
            ex=both[ix,b]*(l[b]==i[b]) if not level else out[0][ix]
            pred=np.column_stack([*out[:4],ex,np.zeros(n),out[4]])*y[:,1:].prod(1)[:,None]
            loss=(pred-y[:,:1])**2;cost.append(loss.mean(0))
            logs.append(np.column_stack([pred,y[:,0],A[:,0]]))
            def sample(s):
                inputs=[views[m][s].ravel() for m in range(4)]+[views[0][ix[s]].ravel(),np.zeros(16),views[4][s].ravel()]
                return dict(t=s,x=np.stack(inputs),a=A[s],given=y[s,1:],true=y[s,0],pred=pred[s])
            data.append([sample(0),sample(loss[:,0].argmax())])
    np.save(here/f'raw{k}.npy',logs);np.save(here/f'state{k}.npy',state)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([787,1]).integers(0,12,(50000,12))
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
