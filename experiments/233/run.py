from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'));cluster=base['old'](188)['cluster']
def sample(P,rng,prob=.5):
    n=len(P);cdf=P.cumsum(2);i=rng.integers(n);C=np.zeros_like(P);stream=[]
    for a,u in zip((rng.random(32768)<prob).astype(int),rng.random(32768)):
        j=cdf[i,a].searchsorted(u);C[i,a,j]+=1
        if len(stream)<5:stream.append((i,a,j))
        i=j
    return C,stream
def estimate(C):
    norm=C.sum(2,keepdims=True);B=np.divide(C,norm,out=np.ones_like(C)/len(C),where=norm>0)
    R=C.transpose(2,1,0);norm=R.sum((1,2),keepdims=True)
    return B,np.divide(R,norm,out=np.ones_like(R)/(2*len(C)),where=norm>0)
def match(B,R,lamp,partner):
    n=len(partner);models={};idx=np.arange(n);keep=~lamp[n:]
    def links(m):return m[n:,None]==m[None,:n]
    def audit(L):return (1-L[idx,partner][keep].mean(),((L.sum(1)==1)&L[idx,partner])[keep].mean())
    models['light']=links(lamp),[]
    for k in ['back','forward','both','support']:
        m=lamp.astype(int);history=[]
        for h in range(6):
            H=np.eye(m.max()+1)[m]
            if k=='support':
                m=base['partition'](np.column_stack((m,((R>0)@H).reshape(2*n,-1))))
            else:
                D=np.zeros((2*n,2*n))
                if k!='forward':
                    p=R@H;D=np.abs(p[:,None]-p[None,:]).sum((2,3))/2
                if k!='back':
                    p=B@H;D=np.maximum(D,np.abs(p[:,None]-p[None,:]).sum(3).max(2)/2)
                D[m[:,None]!=m[None,:]]=1;m=cluster(D)
            L=links(m);history.append(audit(L))
            if k=='back' and h==0:models['one']=L,history.copy()
        models[k]=L,history
    u=v=lamp[:,None];D=[v]
    for i in range(6):
        y=B@v;z=R@u;D.extend([y.reshape(2*n,-1),z.reshape(2*n,-1)])
        v=y.mean(1);u=z.sum(1)
    T=np.column_stack(D);d=((T[n:,None]-T[None,:n])**2).sum(2);d[~links(lamp)]=np.inf
    models['direct']=d==d.min(1,keepdims=True),[]
    models['known']=np.eye(n,dtype=bool)[partner],[]
    return models
def run(rng,P,ref=None,source=.5,target=.5):
    n=len(P);s=rng.permutation(n);t=rng.permutation(n);partner=np.argsort(s)[t]
    if ref is None:ref=rng.integers(n)
    A=P[s][:,:,s];T=P[t][:,:,t];lamp=np.r_[s,t]==ref
    X,sx=sample(A,rng,source);Z,sz=sample(T,rng,target)
    B=np.zeros((2*n,2,2*n));R=B.copy()
    B[:n,:,:n],R[:n,:,:n]=estimate(X);B[n:,:,n:],R[n:,:,n:]=estimate(Z)
    mats=match(B,R,lamp,partner)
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
    m=row['models'];b=m['back'];v=b['regret']
    row['passed']=bool(v<=m['known']['regret']+.01 and m['forward']['regret']-v>=.05 and min(m['one']['regret'],m['direct']['regret'])-v>=.02 and b['unique']>=.90)
    return row
if __name__=='__main__':
    worlds=list(base['worlds']())
    rows=[dict(seed=i,**{name:run(np.random.default_rng([i,j]),P) for j,(name,P,g) in enumerate(worlds)}) for i in range(13300,13320)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

