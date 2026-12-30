from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'290/run.py'))
def weight(stats):return np.clip((stats[0]+.5)/(stats[1]+1),0,1)
def run(seed,w,P,fixed=None):
    rng=np.random.default_rng([seed,w]);sensor=rng.permutation(len(P))%4;S=np.eye(4)[sensor]
    n=4096;L=n+9*512
    x=np.empty(L+1,int);x[0]=rng.integers(len(P));a=rng.integers(2,size=L)
    cdf=P.cumsum(2);cdf[:,:,-1]=1
    for i,r in enumerate(rng.random(L)):x[i+1]=(cdf[x[i],a[i]]<=r).sum()
    X=S[x];z=sensor[x]
    F,W,H=base['unit'](X,a,n);U=base['features'](H,a[1:])
    truth=np.stack([P[:,i]@(P[:,j]@S) for i in range(2) for j in range(2)],1).reshape(-1,2,2,4)
    hist=np.zeros(2);short=np.zeros(2);blocks=[]
    for j in range(1,9):
        end=n+j*512;I=np.arange(n+2,end-1);J=np.arange(1,end-1);T=np.arange(end,end+511)
        assert I[-1]+2==T[0] and T[-1]+2==end+512
        def predict(A,Y,s,t,choices):
            pair=a[s] if choices==2 else 2*a[s]+a[s+1]
            D=base['fit'](A[s-t],pair,Y,choices)
            return base['predict'](A[T-t],D).reshape(-1,2,2,4)
        f=predict(U,H[I],I,2,2);o=predict(U,X[I+2],I,2,4)
        idx=np.arange(len(T));b=a[T+1];pick=(idx,a[T],b);y=X[T+2]
        def update(q):
            d=q[pick]-o[pick]
            return np.array([(d*(y-o[pick])).sum(),(d*d).sum()])
        if fixed is None:hist+=update(f);continue
        s=predict(F,X[J+2],J,1,4)
        h=weight(hist);u=weight(short)
        pay=rng.random((len(T),4));true=truth[x[T]]
        def values(q):return np.einsum('tac,tc->ta',q[idx,:,b],pay)
        actual=values(true);models={}
        for k,q in dict(online=o+h*(f-o),equal=(o+f)/2,fixed=o+fixed*(f-o),forecast=f,observed=o,short=s,blend=o+u*(s-o)).items():
            assert np.allclose(q.sum(-1),1)
            v=values(q);ch=v.argmax(1)
            models[k]=dict(loss=((q[pick]-y)**2).sum(1).mean(),regret=(actual.max(1)-actual[idx,ch]).mean(),pred=q[0,:,b[0]],choice=ch[0])
        t=T[0];blocks.append(dict(models=models,weight=h,shortWeight=u,views=z[t-2:t+1],actions=a[t-2:t+2],first=H[t-1].reshape(2,4),previous=H[t-2].reshape(2,4),truth=true[0,:,b[0]],pay=pay[0],observed=z[t+2],next=z[t+1]))
        hist+=update(f);short+=update(s)
    if fixed is None:return hist
    m={k:{a:np.mean([r['models'][k][a] for r in blocks]) for a in ['loss','regret']} for k in models}
    weights=np.array([r['weight'] for r in blocks])
    def saves(k):return m[k]['loss']-m['online']['loss']>=.002
    return dict(blocks=blocks,models=m,fall=weights[1:3].mean()-weights[-2:].mean()>=.1,win=all(saves(k) for k in ['equal','fixed','forecast','observed']) and all(m['online']['regret']<=m[k]['regret']+.002 for k in ['forecast','observed']),adv=saves('short') and saves('blend'))
if __name__=='__main__':
    worlds=base['worlds']
    fixed=weight(sum(run(i,w,P) for i in range(29320,29324) for w,(_,P,g) in enumerate(worlds)))
    rows=[dict(seed=i,fixed=fixed,**{name:run(i,w,P,fixed) for w,(name,P,g) in enumerate(worlds)}) for i in range(29300,29320)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
