from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'235/run.py'))
a=prev['a'];base=a['base']
def local(C,light,truth,k):
    if k=='given':return truth,0
    if k in ('raw','known'):return np.arange(len(C)),0
    if k=='topology':
        return base['partition'](np.column_stack([light,(C>0).reshape(len(C),-1),(C.transpose(2,1,0)>0).reshape(len(C),-1)]).astype(int)),0
    F,R=a['estimate'](C)
    return prev['split'](light.astype(int),None if k=='past' else F,None if k=='future' else R)
def run(rng,P):
    n=len(P);s=rng.permutation(2*n)//2;t=rng.permutation(3*n)//3;ref=rng.integers(n);lamp=np.r_[s,t]==ref
    A=P[s][:,:,s]/2;T=P[t][:,:,t]/3;keep=t!=ref;right=t[:,None]==s[None,:]
    C,sx=a['sample'](A,rng);D,sz=a['sample'](T,rng)
    B=a['estimate'](C)[0];reward=rng.random((n,64));v=reward[s];opt=reward[t];plan=[]
    for h in range(6):
        plan.append(B@v);v=plan[-1].max(1);opt=(T@opt).max(1)
    light=lamp[len(s):,None]==lamp[None,:len(s)]
    row=dict(n=n,ref=ref,s=s,t=t,source=sx,target=sz,reward=reward[s,0],terms=np.count_nonzero(B),minimum=min(C.sum(2).min(),D.sum(2).min()),models={})
    for k in ('raw','joint','past','future','topology','given','known'):
        g,p=local(C,s==ref,s,k);h,q=local(D,t==ref,t,k)
        X=prev['pool'](C,g);Y=prev['pool'](D,h)
        l=(s==ref)[np.unique(g,return_index=True)[1]];r=(t==ref)[np.unique(h,return_index=True)[1]]
        assert np.array_equal(l[g],s==ref) and np.array_equal(r[h],t==ref)
        if k=='known':L=right;cost=0;hist=[]
        else:L,cost,hist,_=prev['identify'](X,Y,np.r_[l,r],'both')
        full=L[h][:,g];empty=~L.any(1)
        W=np.where(empty[:,None],l[None,:]==r[:,None],L).astype(float);W/=W.sum(1,keepdims=True)
        v=base['pooled'](g)@reward[s];F=a['estimate'](X)[0];actual=reward[t]
        for i in range(6):
            Q=F@v;v=Q.max(1);avg=(W@Q.reshape(len(X),-1)).reshape(len(Y),2,-1)[h]
            y=T@actual;actual=np.where(avg.argmax(1),y[:,1],y[:,0])
        loss=opt-actual;assert loss.min()>-1e-9
        row['models'][k]=dict(unique=np.all(full==right,1)[keep].mean(),lost=(~(full&right).any(1))[keep].mean(),missing=empty[h][keep].mean(),regret=loss[keep].mean(),pairs=p+q+cost,terms=6*np.count_nonzero(F),sourceN=len(X),targetN=len(Y),groups=hist,match=[np.flatnonzero(l) for l in full],q=avg[:,:,0],actual=y[:,:,0],g=g,h=h)
    M=row['models']
    for d in M.values():d['pass']=bool(d['regret']<=M['known']['regret']+.01 and d['unique']>=.9 and d['terms']<=M['known']['terms']*.5)
    return row
if __name__=='__main__':
    worlds=list(a['base']['worlds']())
    rows=[dict(seed=i,**{name:run(np.random.default_rng([i,j]),P) for j,(name,P,g) in enumerate(worlds)}) for i in range(13700,13720)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

