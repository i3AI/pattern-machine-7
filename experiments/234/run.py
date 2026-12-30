from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'233/run.py'))
sample,estimate,match=prev['sample'],prev['estimate'],prev['match']
def standard(P):
    n=len(P);M=P.mean(1)
    pi=np.linalg.lstsq(np.vstack([M.T-np.eye(n),np.ones(n)]),np.r_[np.zeros(n),1],rcond=None)[0]
    pi=np.maximum(pi,0);pi/=pi.sum()
    assert np.max(abs(pi@M-pi))<1e-8
    J=(P*pi[:,None,None]*.5).transpose(2,1,0);tot=J.sum((1,2),keepdims=True)
    return np.divide(J,tot,out=np.ones_like(J)/(2*n),where=tot>1e-12)
def run(rng,P,ref=None,source=.5,target=.5):
    n=len(P);s=rng.permutation(n);t=rng.permutation(n);partner=np.argsort(s)[t]
    if ref is None:ref=rng.integers(n)
    A=P[s][:,:,s];T=P[t][:,:,t];lamp=np.r_[s,t]==ref
    X,sx=sample(A,rng,source);Z,sz=sample(T,rng,target)
    B=np.zeros((2*n,2,2*n));R=B.copy()
    B[:n,:,:n],R[:n,:,:n]=estimate(X);B[n:,:,n:],R[n:,:,n:]=estimate(Z)
    mats=match(B,R,lamp,partner)
    E=np.zeros_like(B);E[:n,:,:n]=A;E[n:,:,n:]=T
    for name,F in [('standard',B),('exact',E)]:
        U=np.zeros_like(F)
        for i in (0,n):
            sl=slice(i,i+n);U[sl,:,sl]=standard(F[sl,:,sl])
        if name=='exact':assert np.allclose(U,E.transpose(2,1,0)*.5)
        d=match(F,U,lamp,partner)
        for k in ('back','both'):mats[name+k.title()]=d[k]
    reward=rng.random((n,64));v=reward;opt=reward[partner];plan=[]
    for i in range(6):
        plan.append(B[:n,:,:n]@v);v=plan[-1].max(1);opt=(T@opt).max(1)
    keep=~lamp[n:];row=dict(n=n,s=s,t=t,ref=ref,partner=partner,reward=reward[:,0],sourceQ=plan[-1][:,:,0],models={},source=sx,target=sz,minimum=min(X.sum(2).min(),Z.sum(2).min()))
    for k,(L,history) in mats.items():
        empty=~L.any(1);right=L[np.arange(n),partner];unique=right&(L.sum(1)==1)
        W=np.where(empty[:,None],mats['light'][0],L).astype(float);W/=W.sum(1,keepdims=True)
        actual=reward[partner]
        for Q in plan:
            avg=(W@Q.reshape(n,-1)).reshape(Q.shape);y=T@actual;actual=np.where(avg.argmax(1),y[:,1],y[:,0])
        loss=opt-actual
        assert loss.min()>-1e-9
        row['models'][k]=dict(unique=unique[keep].mean(),missing=empty[keep].mean(),lost=1-right[keep].mean(),regret=loss[keep].mean(),history=history,match=[np.flatnonzero(l) for l in L],q=avg[:,:,0],actual=y[:,:,0])
    m=row['models'];d=m['standardBack'];v=d['regret']
    row['passed']=bool(v<=m['known']['regret']+.01 and m['back']['regret']-v>=.05 and m['forward']['regret']-v>=.03 and d['unique']>=.90)
    row['close']=bool(m['standardBoth']['regret']<=m['exactBoth']['regret']+.02)
    return row
if __name__=='__main__':
    worlds=list(prev['base']['worlds']());rows=[]
    for i in range(13400,13420):
        row=dict(seed=i)
        for j,(name,P,g) in enumerate(worlds):
            a,b=[run(np.random.default_rng([i,j]),P,target=p) for p in (.5,.25)]
            assert np.array_equal(a['reward'],b['reward']) and np.array_equal(a['sourceQ'],b['sourceQ']) and a['ref']==b['ref']
            row[name]=dict(matched=a,shift=b)
        rows.append(row)
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

