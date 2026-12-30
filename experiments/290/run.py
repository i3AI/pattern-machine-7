from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
worlds=list(runpy.run_path(str(here.parent/'228/run.py'))['worlds']())
def features(X,a):
    return np.einsum('bi,bj,bk->bijk',np.eye(2)[a],X[:-1],X[1:]).reshape(len(a),-1)
def fit(F,A,Y,n):
    out=[]
    for j in range(n):
        X=F[A==j];T=Y[A==j]
        x=X.mean(0);t=T.mean(0)
        B=np.linalg.solve((X-x).T@(X-x)+np.eye(len(x)),(X-x).T@(T-t))
        out.append(np.vstack((B,t-x@B)))
    return np.hstack(out)
def predict(F,W):
    v=(F@W[:-1]+W[-1]).reshape(len(F),-1,4).clip(min=0)
    assert np.all(v.sum(2)>0)
    return v/v.sum(2,keepdims=True)
def unit(X,a,N):
    F=features(X,a)
    W=fit(F[:N-1],a[1:N],X[2:N+1],2)
    return F,W,predict(F,W).reshape(len(F),-1)
def run(seed,w,P):
    rng=np.random.default_rng([seed,w]);N=8192;L=4096
    sensor=rng.permutation(len(P))%4;S=np.eye(4)[sensor]
    x=np.empty(N+L+1,int);x[0]=rng.integers(len(P));a=rng.integers(2,size=N+L)
    cdf=P.cumsum(2);cdf[:,:,-1]=1
    for i,r in enumerate(rng.random(N+L)):x[i+1]=(cdf[x[i],a[i]]<=r).sum()
    z=sensor[x];X=S[x]
    F,W,H=unit(X,a,N);U,B,R=unit(H,a[1:],N-1)
    # Row zero of U ends at original time 2. Training origins t=2 through N-2.
    T=np.arange(N,N+L-1);I=np.arange(2,N-1)
    keys=(((z[:-2]*2+a[:-1])*4+z[1:-1])*2+a[1:])*4+z[2:]
    assert np.array_equal(F.argmax(1),(a*4+z[:-1])*4+z[1:])
    pair=2*a[I]+a[I+1]
    pred={'repeat':R[T-2].reshape(-1,2,2,4)};size={'repeat':W.size+B.size}
    for k,Q in [('matched',U),('direct',np.eye(256)[keys]),('short',F[1:])]:
        D=fit(Q[I-2],pair,X[I+2],4)
        pred[k]=predict(Q[T-2],D).reshape(-1,2,2,4)
        size[k]=D.size+(W.size if k=='matched' else 0)
    one=H[T-1].reshape(-1,2,4)
    trans=predict(np.eye(32),W).reshape(2,4,4,2,4)
    pred['chain']=np.einsum('taj,atjbk->tabk',one,trans[:,z[T]])
    size['chain']=W.size
    true=np.stack([P[:,i]@(P[:,j]@S) for i in range(2) for j in range(2)],1).reshape(-1,2,2,4)[x[T]]
    pay=rng.random((len(T),4));b=a[T+1];idx=np.arange(len(T))
    def values(q):return np.einsum('tac,tc->ta',q[idx,:,b],pay)
    actual=values(true);models={}
    for k,q in pred.items():
        assert np.allclose(q.sum(-1),1)
        v=values(q);ch=v.argmax(1)
        regret=actual.max(1)-actual[idx,ch]
        err=((q[idx,a[T],b]-X[T+2])**2).sum(1)
        models[k]=dict(regret=regret.mean(),loss=err.mean(),size=size[k],pred=q[:6],choice=ch[:6],values=v[:6])
    m=models['repeat']['regret']
    return dict(models=models,seen=len(set(x[:N+1])),views=np.stack([z[T[:6]+j] for j in [-2,-1,0]],1),actions=np.stack([a[T[:6]+j] for j in [-2,-1,0,1]],1),first=one[:6],previous=H[T[:6]-2].reshape(-1,2,4),truth=true[:6],pay=pay[:6],value=actual[:6],observed=z[T[:6]+2],next=z[T[:6]+1],win=all(models[k]['regret']-m>=.005 for k in ['short','chain']) and m<=models['direct']['regret']+.002,adv=all(models[k]['regret']-m>=.003 for k in ['matched','direct']))
if __name__=='__main__':
    rows=[dict(seed=i,**{name:run(i,w,P) for w,(name,P,g) in enumerate(worlds)}) for i in range(29000,29020)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
