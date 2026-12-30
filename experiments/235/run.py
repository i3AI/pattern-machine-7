from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'233/run.py'))
cluster=a['cluster']
def split(m,F,R):
    n=len(m);out=np.zeros(n,int);k=0;pairs=0
    for j in range(m.max()+1):
        I=np.flatnonzero(m==j);pairs+=len(I)*(len(I)-1)//2
        if len(I)==1:u=np.zeros(1,int)
        else:
            D=np.zeros((len(I),len(I)))
            if F is not None:
                x=F[I];D=np.abs(x[:,None]-x[None,:]).sum(-1).max(-1)/2
            if R is not None:
                x=R[I];D=np.maximum(D,np.abs(x[:,None]-x[None,:]).sum((2,3))/2)
            u=cluster(D)
        out[I]=u+k;k+=u.max()+1
    return out,pairs
def pool(C,m):
    H=np.eye(m.max()+1)[m];return np.stack([H.T@x@H for x in C.transpose(1,0,2)],1)
def identify(C,D,lamp,key):
    n=len(C);ix=np.arange(len(lamp));cost=0
    if key=='separate':
        x,p=split(lamp[:n].astype(int),a['estimate'](C)[0],None)
        y,q=split(lamp[n:].astype(int),a['estimate'](D)[0],None)
        C=pool(C,x);D=pool(D,y);ix=np.r_[x,y+len(C)];cost=p+q
    m=lamp[np.unique(ix,return_index=True)[1]].astype(int)
    B,R=[np.zeros((len(m),2,len(m))) for _ in range(2)]
    l=len(C);B[:l,:,:l],R[:l,:,:l]=a['estimate'](C);B[l:,:,l:],R[l:,:,l:]=a['estimate'](D)
    hist=[];trace=[]
    for h in range(1 if key=='one' else 6):
        H=np.eye(m.max()+1)[m]
        m,p=split(m,None if key=='back' else B@H,R@H)
        cost+=p;hist.append(int(m.max()+1));v=m[ix];trace.append(v[n:,None]==v[None,:n])
        if m.max()+1==H.shape[1]:break
    return trace[-1],cost,hist,trace
def run(rng,P):
    n=len(P);s=rng.permutation(2*n)//2;t=rng.permutation(3*n)//3;ref=rng.integers(n);lamp=np.r_[s,t]==ref
    A=P[s][:,:,s]/2;T=P[t][:,:,t]/3;keep=t!=ref;right=t[:,None]==s[None,:]
    C,sx=a['sample'](A,rng);D,sz=a['sample'](T,rng)
    B=a['estimate'](C)[0];reward=rng.random((n,64));v=reward[s];opt=reward[t];plan=[]
    for h in range(6):
        plan.append(B@v);v=plan[-1].max(1);opt=(T@opt).max(1)
    light=lamp[len(s):,None]==lamp[None,:len(s)]
    row=dict(n=n,ref=ref,s=s,t=t,source=sx,target=sz,reward=reward[s,0],terms=np.count_nonzero(B),minimum=min(C.sum(2).min(),D.sum(2).min()),models={})
    for k in ('light','one','back','both','separate','exactBoth','known'):
        if k in ('light','known'):L,cost,hist,trace=(light if k=='light' else right),0,[],[]
        else:L,cost,hist,trace=identify(A if k=='exactBoth' else C,T if k=='exactBoth' else D,lamp,k)
        def stats(M):return [np.any(right&~M,1)[keep].mean(),np.all(M==right,1)[keep].mean()]
        lost,unique=stats(L);empty=~L.any(1);W=np.where(empty[:,None],light,L).astype(float);W/=W.sum(1,keepdims=True)
        if k=='exactBoth':assert lost==0
        actual=reward[t]
        for Q in plan:
            avg=(W@Q.reshape(len(s),-1)).reshape(len(t),2,-1);y=T@actual;actual=np.where(avg.argmax(1),y[:,1],y[:,0])
        loss=opt-actual;assert loss.min()>-1e-9
        row['models'][k]=dict(unique=unique,lost=lost,missing=empty[keep].mean(),regret=loss[keep].mean(),pairs=cost,groups=hist,history=[stats(M) for M in trace],match=[np.flatnonzero(l) for l in L],q=avg[:,:,0],actual=y[:,:,0])
    M=row['models']
    for d in M.values():d['pass']=bool(d['regret']<=M['known']['regret']+.01 and d['unique']>=.9 and M['one']['regret']-d['regret']>=.03)
    return row
if __name__=='__main__':
    worlds=list(a['base']['worlds']())
    rows=[dict(seed=i,**{name:run(np.random.default_rng([i,j]),P) for j,(name,P,g) in enumerate(worlds)}) for i in range(13500,13520)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

