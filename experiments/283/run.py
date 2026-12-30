from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'280/run.py'))
def key(x,a,y):return (x*4+a)*64+y
def get(z,a):
    u=key(z[:-1],a,z[1:])
    return u
def probs(g,a,y,n,m):
    c=np.bincount((g*4+a)*m+y,minlength=n*4*m).reshape(n,4,m)
    prior=c.sum(0)+1/m;prior/=prior.sum(1,keepdims=True)
    return (c+prior)/(c.sum(2,keepdims=True)+1)
def fit(keys,a,y,m):
    ids,g,w=np.unique(keys,return_inverse=True,return_counts=True)
    X=probs(g,a,y,len(ids),m).reshape(len(ids),-1)
    centers=[];err=np.full(len(ids),np.inf);i=w.argmax()
    for _ in range(min(len(ids),64)):
        centers.append(X[i]);err=np.minimum(err,((X-X[i])**2).sum(1))
        i=(err*w).argmax()
        if err[i]<1e-20:break
    C=np.array(centers)
    for _ in range(12):
        labels=((C**2).sum(1)-2*X@C.T).argmin(1)
        for j in range(len(C)):
            ix=labels==j
            if ix.any():C[j]=np.average(X[ix],weights=w[ix],axis=0)
    labels=np.unique(labels,return_inverse=True)[1]
    def apply(k):
        ix=np.searchsorted(ids,k).clip(max=len(ids)-1)
        return np.where(ids[ix]==k,labels[ix],-1)
    return apply,len(ids)
def entropy(z,a,y):
    _,i=np.unique(z*4+a,return_inverse=True)
    C=np.bincount(i*16+y,minlength=(max(i)+1)*16).reshape(-1,16)
    p=C/C.sum(1,keepdims=True)
    return -(C*np.log2(np.maximum(p,1e-100))).sum()/len(y),p[i]
def run(seed):
    rng=np.random.default_rng(seed);M,_,_=base['world'](rng)
    sensor=(M==np.arange(256)[:,None])@(1<<np.arange(4))
    N=131072;L=32768;A=rng.integers(4,size=N+2*L);x=np.empty(len(A)+1,int);x[0]=rng.integers(256)
    for i,c in enumerate(A):x[i+1]=M[x[i],c]
    Z=sensor[x];z=Z[:N+1];a=A[:N]
    t=get(z,a);f,n1=fit(t[:-1],a[1:],z[2:],16);b=f(t)
    # Last training input can first occur at the last observation and have no next outcome.
    v=(b[:-2]>=0)&(b[1:-1]>=0)&(b[2:]>=0)
    h,n2=fit(get(b,a[1:])[:-1][v],a[2:][v],b[2:][v],max(b)+1)
    full=key(t[:-1],a[1:],z[2:])
    direct,n3=fit(full[:-1],a[2:],z[3:],16)
    def encode(s,r):
        t1=key(s[:,0],r[:,0],s[:,1]);t2=key(s[:,1],r[:,1],s[:,2])
        u=f(t1);w=f(t2);whole=key(t1,r[:,1],s[:,2])
        return dict(now=s[:,2],two=t2,three=whole,first=w,repeat=np.where((u<0)|(w<0),-1,h(key(u,r[:,1],w))),direct=direct(whole))
    def part(i):
        s=np.lib.stride_tricks.sliding_window_view(Z[i:i+L+1],4)
        r=np.lib.stride_tricks.sliding_window_view(A[i:i+L],3)
        return encode(s,r),r[:,2],s[:,3],s[:6,:3],r[:6]
    train,ac,y,_,_=part(N);test,act,target,views,actions=part(N+L)
    u=np.arange(256*64);q=u//64;R=(u[:,None]>>np.array([4,2,0]))&3;S=[sensor[q]]
    for c in R.T:q=M[q,c];S.append(sensor[q])
    E=encode(np.stack(S,1),R)
    models={}
    for k,g in train.items():
        ids,i=np.unique(g[g>=0],return_inverse=True)
        def lookup(z):
            ix=np.searchsorted(ids,z).clip(max=len(ids)-1)
            return np.where(ids[ix]==z,ix,len(ids))
        # Reserve an empty row for unseen or unknown inputs.
        seen=g>=0
        Q=probs(i,ac[seen],y[seen],len(ids)+1,16)
        j=lookup(test[k]);p=Q[j,act]
        loss=-np.log2(p[np.arange(len(target)),target]).mean()
        risk,ideal=entropy(E[k],R[:,2],S[3])
        models[k]=dict(loss=loss,risk=risk,unknown=(test[k]<0).mean(),fallback=(j==len(ids)).mean(),codes=len(ids),pred=p[:6],inputs=test[k][:6])
        # Match examples on both the code and the planned action.
        pairs,idx=np.unique(E[k]*4+R[:,2],return_index=True)
        models[k]['ideal']=ideal[idx[np.searchsorted(pairs,test[k][:6]*4+act[:6])]]
    gain=models['now']['risk']-models['three']['risk']
    kept=(models['now']['risk']-models['repeat']['risk'])/gain
    return dict(seed=seed,views=views,actions=actions,target=target[:6],keys=[n1,n2,n3],models=models,gain=gain,kept=kept,passInfo=kept>=.75 and models['first']['risk']-models['repeat']['risk']>=.01,passLoss=all(models[k]['loss']-models['repeat']['loss']>=.02 for k in ('direct','three')))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28300,28320)],default=lambda x:x.tolist(),allow_nan=False))
