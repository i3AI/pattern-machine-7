from pathlib import Path
import runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
def signature(columns):
    # Remove dot-product noise before decimal rounding at half-way cases.
    return base["partition"](np.column_stack(columns).round(14))
def keys(P,lamp):
    n=len(P);m=lamp.astype(int);q=lamp[:,None];v=q;D=[v];S=[v];widths=[]
    maps={'light':m}
    for i in range(6):
        z=P@np.eye(m.max()+1)[m];widths.append(1+2*z.shape[2])
        m=base['partition'](np.column_stack((m,z.reshape(n,-1))))
        if not i:maps['one']=m
        y=P@v;D.append(y.reshape(n,-1));v=y.mean(1)
        q=(P@q).reshape(n,-1);S.append(q)
    maps.update(repeat=m,direct=signature(D),sequence=signature(S))
    return maps,widths
def case(P,rng,ref,reward):
    n=len(P);s=rng.permutation(n);t=rng.permutation(n);orig=np.argsort(s)[t];keep=t!=ref
    A=P[s][:,:,s];B=P[t][:,:,t];block=np.zeros((2*n,2,2*n));block[:n,:,:n]=A;block[n:,:,n:]=B
    lamp=np.r_[s,t]==ref
    maps,widths=keys(block,lamp);maps['known']=np.r_[s,t]
    v=reward[s];plan=[]
    for i in range(6):
        plan.append(A@v);v=plan[-1].max(1)
    d=dict(ref=ref,s=s,t=t,partner=orig,widths=widths,reward=reward[s,0],sourceQ=plan[-1][:,:,0],models={})
    for k,m in maps.items():
        links=m[n:,None]==m[None,:n]
        assert links[np.arange(n),orig].all()
        count=links.sum(1);W=links/count[:,None]
        actual=reward[t]
        for Q in plan:
            avg=(W@Q.reshape(n,-1)).reshape(Q.shape);a=avg.argmax(1)
            y=B@actual;actual=np.where(a,y[:,1],y[:,0])
        regret=v[orig]-actual
        assert regret.min()>-1e-9
        if k=='known':assert abs(regret).max()<1e-9
        d['models'][k]=dict(unique=(count[keep]==1).mean(),regret=regret[keep].mean(),worst=regret[keep].max(),groups=len(np.unique(m)),match=m,q=avg[:,:,0],actual=y[:,:,0])
    return d
def run(rng,name,P,g):
    reward=rng.random((len(P),64));cases=[case(P,rng,i,reward) for i in range(len(P))]
    summary={k:{f:np.mean([d['models'][k][f] for d in cases]) for f in ('unique','regret','groups')} for k in cases[0]['models']}
    return dict(seed=13200,world=name,n=len(P),cases=cases,models=summary)
if __name__=='__main__':
    rng=np.random.default_rng(13200)
    rows=[run(rng,*world) for world in base['worlds']()]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

