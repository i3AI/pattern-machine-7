from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'235/run.py'))
a=prev['a']
def weights(C,D,lamp,right,keep):
    n=len(C);N=len(lamp)
    B=np.zeros((N,2,N));R=B.copy()
    B[:n,:,:n],R[:n,:,:n]=a['estimate'](C);B[n:,:,n:],R[n:,:,n:]=a['estimate'](D)
    allowed=lamp[:,None]==lamp[None,:];K=allowed.astype(float)
    history=[];out={}
    def normalize(X):return X/X.sum(1,keepdims=True)
    def best(L):return normalize(L==L.max(1,keepdims=True))
    u=v=lamp[:,None];sig=[v]
    for h in range(6):
        H=sum(T@K@T.T for T in (B[:,0],B[:,1],R[:,0],R[:,1]))
        assert np.allclose(H,H.T)
        diag=H.diagonal();d=np.maximum(0,diag[:,None]+diag[None,:]-H-H.T)
        score=np.where(allowed,-d/(2*.15**2),-np.inf)
        K=np.exp(score);L=score[n:,:n]
        W=normalize(np.exp(L-L.max(1,keepdims=True)))
        assert np.isfinite(W).all()
        history.append([(W*right).sum(1)[keep].mean(),(best(L)*right).sum(1)[keep].mean()])
        if h==0:out['one']=W
        y=B@v;z=R@u;sig.extend([y.reshape(N,-1),z.reshape(N,-1)])
        v=y.mean(1);u=z.sum(1)
    S=np.column_stack(sig)
    out.update(soft=W,nearest=best(L),direct=best(np.where(allowed[n:,:n],-((S[n:,None]-S[None,:n])**2).sum(2),-np.inf)))
    return out,history
def run(rng,P):
    n=len(P);s=rng.permutation(2*n)//2;t=rng.permutation(3*n)//3;ref=rng.integers(n);lamp=np.r_[s,t]==ref
    A=P[s][:,:,s]/2;T=P[t][:,:,t]/3;keep=t!=ref;right=t[:,None]==s[None,:]
    C,sx=a['sample'](A,rng);D,sz=a['sample'](T,rng)
    B=a['estimate'](C)[0];reward=rng.random((n,64));v=reward[s];opt=reward[t];plan=[]
    for h in range(6):
        plan.append(B@v);v=plan[-1].max(1);opt=(T@opt).max(1)
    light=lamp[len(s):,None]==lamp[None,:len(s)]
    row=dict(n=n,ref=ref,s=s,t=t,source=sx,target=sz,reward=reward[s,0],terms=np.count_nonzero(B),minimum=min(C.sum(2).min(),D.sum(2).min()),models={})
    models,row['history']=weights(C,D,lamp,right,keep)
    exact,row['exactHistory']=weights(A,T,lamp,right,keep)
    models.update(exactSoft=exact['soft'],known=right/2)
    for key in ['hard','separate']:
        L=prev['identify'](C,D,lamp,'both' if key=='hard' else key)[0]
        L=np.where(L.any(1)[:,None],L,light)
        models[key]=L/L.sum(1,keepdims=True)
    for k,W in models.items():
        actual=reward[t]
        for Q in plan:
            avg=(W@Q.reshape(len(s),-1)).reshape(len(t),2,-1);y=T@actual;actual=np.where(avg.argmax(1),y[:,1],y[:,0])
        loss=opt-actual;assert loss.min()>-1e-9
        top=W==W.max(1,keepdims=True)
        row['models'][k]=dict(mass=(W*right).sum(1)[keep].mean(),best=((top*right).sum(1)/top.sum(1))[keep].mean(),regret=loss[keep].mean(),weights=W[:6],q=avg[:6,:,0],actual=y[:6,:,0])
    return row
if __name__=='__main__':
    worlds=list(a['base']['worlds']())
    rows=[dict(seed=i,**{name:run(np.random.default_rng([i,j]),P) for j,(name,P,g) in enumerate(worlds)}) for i in range(13600,13620)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

