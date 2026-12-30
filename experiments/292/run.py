from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'290/run.py'))
def correct(F,b,y):
    return F+2*np.eye(2)[b,:,None]*(y[:,None]-F)
def run(seed,w,P):
    rng=np.random.default_rng([seed,w]);sensor=rng.permutation(len(P))%4;S=np.eye(4)[sensor]
    n=4096;N=2*n;L=3*n
    x=np.empty(L+1,int);x[0]=rng.integers(len(P));a=rng.integers(2,size=L)
    cdf=P.cumsum(2);cdf[:,:,-1]=1
    for i,r in enumerate(rng.random(L)):x[i+1]=(cdf[x[i],a[i]]<=r).sum()
    X=S[x];z=sensor[x]
    F,W,H=base['unit'](X,a,n)
    U=base['features'](H,a[1:]);T=np.arange(N,L-1)
    truth=np.stack([P[:,i]@(P[:,j]@S) for i in range(2) for j in range(2)],1).reshape(-1,2,2,4)[x[T]]
    pay=rng.random((len(T),4));b=a[T+1];idx=np.arange(len(T))
    def values(q):return np.einsum('tac,tc->ta',q[idx,:,b],pay)
    actual=values(truth)
    row=dict(views=np.stack([z[T[:6]+j] for j in [-2,-1,0]],1),actions=np.stack([a[T[:6]+j] for j in [-2,-1,0,1]],1),previous=H[T[:6]-2].reshape(-1,2,4),first=H[T[:6]-1].reshape(-1,2,4),truth=truth[:6],pay=pay[:6],value=actual[:6],observed=z[T[:6]+2],next=z[T[:6]+1])
    for length in [512,4096]:
        I=np.arange(n+2,n+length-1);Y=X[I+2];later=H[I].reshape(-1,2,4)
        targets=dict(corrected=correct(later,a[I+1],Y),forecast=later,uniform=correct(np.full_like(later,.25),a[I+1],Y),observed=Y)
        test=rng.integers(4,size=(len(I),2));y0=np.eye(4)[test[:,0]];y1=np.eye(4)[test[:,1]]
        assert np.allclose((correct(later,np.zeros(len(I),int),y0)+correct(later,np.ones(len(I),int),y1))/2,np.eye(4)[test])
        models={}
        for k,v in targets.items():
            direct=k=='observed'
            D=base['fit'](U[I-2],2*a[I]+a[I+1] if direct else a[I],v.reshape(len(I),-1),4 if direct else 2)
            assert D.size+W.size==2328
            q=base['predict'](U[T-2],D).reshape(-1,2,2,4)
            val=values(q);ch=val.argmax(1)
            reg=actual.max(1)-actual[idx,ch];err=((q[idx,a[T],b]-X[T+2])**2).sum(1)
            models[k]=dict(loss=err.mean(),regret=reg.mean(),pred=q[:6],choice=ch[:6],values=val[:6],target=v[:6])
        c=models['corrected'];o=models['observed']
        row[length]=dict(models=models,fix=models['forecast']['loss']-c['loss']>=.005 and c['loss']<=o['loss']+.003,win=all(models[k]['loss']-c['loss']>=.005 for k in ['observed','uniform']) and c['regret']<=o['regret']+.002)
        row['train']=dict(views=np.stack([z[I[:6]+j] for j in [-2,-1,0,1,2]],1),actions=np.stack([a[I[:6]+j] for j in [-2,-1,0,1]],1))
    return row
if __name__=='__main__':
    rows=[dict(seed=i,**{name:run(i,w,P) for w,(name,P,g) in enumerate(base['worlds'])}) for i in range(29200,29220)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
