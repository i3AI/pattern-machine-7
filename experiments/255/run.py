from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
src=runpy.run_path(str(here.parent/'233/run.py'))
L=4096
def d2(x,c):return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*(x@c.T)
def fit(V,k,w=None):
    x=V.reshape(len(V),-1)
    if w is None:w=np.ones(len(x))
    c=[x[w.argmax()]];d=np.full(len(x),np.inf)
    for i in range(k-1):
        d=np.minimum(d,((x-c[-1])**2).sum(1));c.append(x[d.argmax()])
    c=np.array(c)
    for _ in range(12):
        z=d2(x,c).argmin(1)
        for i in range(k):
            mask=z==i
            if w[mask].sum():c[i]=w[mask]@x[mask]/w[mask].sum()
    return c.reshape((k,)+V.shape[1:]),d2(x,c).argmin(1)
def assign(V,C):return d2(V.reshape(len(V),-1),C.reshape(len(C),-1)).argmin(1)
def top(A,F):
    both=np.concatenate([A,F],axis=1)
    parents,u=fit(F[:L],4)
    children=[]
    for j0 in range(4):
        sub=A[:L][u==j0]
        if len(sub)<2:children.extend([sub[0] if len(sub) else A[:L].mean(0)]*2)
        else:children.extend(fit(sub,2)[0])
    children=np.array(children)
    def combined():return np.concatenate([children,np.repeat(parents,2,axis=0)],axis=1)
    for _ in range(12):
        ix=assign(both[:L],combined())
        for j0 in range(8):
            mask=ix==j0
            if mask.any():children[j0]=A[:L][mask].mean(0)
        for j0 in range(4):
            mask=ix//2==j0
            if mask.any():parents[j0]=F[:L][mask].mean(0)
    return assign(both,combined())
def run(seed,j,P):
    rng=np.random.default_rng([seed,j]);n=len(P);s=rng.permutation(n);P=P[s][:,:,s]
    C,_=src['sample'](P,rng);B=src['estimate'](C)[0];prior=C.sum((1,2))/C.sum()
    N=2*L+2048+6;X=np.empty(N+1,int);X[0]=rng.integers(n);a=rng.integers(2,size=N)
    b=np.empty((N,8),int);post=np.zeros((N,n));p=prior
    for i in range(N):
        x=X[i];t=rng.choice(n-1,7,replace=False);t+=t>=x;b[i]=rng.permutation(np.r_[t,x])
        v=p[b[i]]
        if not v.sum():v=prior[b[i]]
        post[i,b[i]]=v/v.sum()
        p=post[i,b[i]]@B[b[i],a[i]]
        X[i+1]=rng.choice(n,p=P[x,a[i]])
    def predict(x):return (x@B.reshape(n,-1)).reshape(-1,2,n)
    T=L+2048;I=np.arange(T,T+L);V=np.arange(L,T-6);J=np.arange(L)
    D=B.mean(1);A=predict(post[:T+L])
    F=[A@np.linalg.matrix_power(D,h) for h in range(6)]
    tops=['h'+str(h) for h in range(2,7)]
    codes={k:top(A,F[h]) for h,k in enumerate(tops,1)}
    for k,x in [('short',A),('all',np.concatenate(F,axis=1))]:
        c,_=fit(x[:L],8);codes[k]=assign(x,c)
    codes['full']=None
    models={}
    def brier(q,idx,h):
        v=q[idx,a[idx]]
        return ((v*v).sum(1)+1-2*v[np.arange(len(idx)),X[idx+h]]).mean()
    for k,z in codes.items():
        if z is not None:
            H=np.eye(8)[z[:L]].T
            H[H.sum(1)==0]=1;H/=H.sum(1,keepdims=True)
            tables=[(H@v[:L].reshape(L,-1)).reshape(8,2,n) for v in F]
        def read(h):return F[h] if z is None else tables[h][z]
        scores=[brier(read(h),V,h+1) for h in range(6)]
        models[k]=dict(validation=np.mean(scores),valid=scores,code=z[I[:2]] if z is not None else None)
        if z is not None:models[k]['tables']=tables
    choice=min(tops,key=lambda k:models[k]['validation'])
    y=rng.random((n,32));truth=[]
    for h in range(6):
        true=P@np.linalg.matrix_power(P.mean(1),h)@y
        truth.append(true[X[I[:2]],:,0])
        for k,m in models.items():
            z=codes[k];q=F[h] if z is None else m['tables'][h][z]
            assert np.allclose(q.sum(2),1)
            v=q[I]@y;act=v.argmax(1)
            gap=true[X[I]].max(1)-true[X[I,None],act,np.arange(32)]
            assert gap.min()>-1e-10
            m.setdefault('steps',[]).append(dict(loss=brier(q,I,h+1),regret=gap.mean(),values=v[:2,:,0],prob=q[I[:2],a[I[:2]]]))
    for m in models.values():
        m.pop('tables',None)
        for k in ('loss','regret'):m[k]=np.mean([p[k] for p in m['steps']])
    hindsight=min(tops,key=lambda k:models[k]['regret'])
    e=I[:2]
    return dict(choice=choice,hindsight=hindsight,models=models,cases=dict(truth=truth,goal=y[:,0],state=X[e],candidates=b[e],posterior=post[e[:,None],b[e]],action=a[e],future=[X[e+h] for h in range(1,7)]))
def trial(i):
    row=dict(seed=i);allrows=[]
    for j,(name,P,g) in enumerate(src['base']['worlds']()):
        r=run(i,j,P);row[name]=r
        m=r['models'];v={k:x['regret'] for k,x in m.items()}
        v['random']=np.mean([v['h'+str(h)] for h in range(2,7)])
        v['choose']=v[r['choice']];v['best']=v[r['hindsight']];allrows.append(v)
    a={k:np.mean([v[k] for v in allrows]) for k in allrows[0]}
    fixed=min(a['h'+str(h)] for h in range(2,7))
    row.update(avg=a,possible=bool(fixed-a['best']>=.001),passed=bool(a['choose']<=a['best']+.001 and a['choose']+.001<=min(a['random'],a['all'],a['short'],fixed)))
    return row
if __name__=='__main__':
    rows=[trial(i) for i in range(15500,15520)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
