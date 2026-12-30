import numpy as np,importlib.util,json
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'060/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def partition(X,sim=False):
    A=X if sim else X[:-1]
    B=X if sim else X[1:]
    return m.group((B-B.mean(0)).T@(A-A.mean(0)),.50)
def pool(c):
    return np.eye(c.max()+1)[c]/np.bincount(c)
def events(x,c):
    z=x@pool(c)
    z=np.where(z==0,x[:,np.unique(c,return_index=True)[1]],z)
    return (np.diff(np.sign(z),axis=0)!=0).astype(float)
def world(seed,null):
    rng=np.random.default_rng(seed)
    N=5120
    d=rng.permutation(48)//4;family=np.arange(12) if null else np.arange(12)//4
    query=np.unique(d,return_index=True)[1]
    busy=((rng.random((N,12))<.08).cumsum(0)+rng.integers(2,size=12))%2
    assert .06 < np.mean(np.diff(busy,axis=0)!=0) < .10
    flips=(rng.random((N,12))<np.where(busy[:,family],.60,.04)).astype(int)
    sw=np.vstack([rng.choice([-1,1],12),1-2*flips]).cumprod(0)
    x=sw[:,d]*(1-2*(rng.random((N+1,48))<.20))
    out=[]
    for n in [512,4096]:
        first=partition(x[:n]);sync=partition(x[:n],True)
        test=slice(n-2,n-2+1024)
        target=flips[n-1:n-1+1024]
        models={}
        for name,c in [('repeat',first),('raw',np.arange(48)),('sync',sync),('given',d)]:
            E=events(x,c);train=E[:n-1]
            g=family if name=='given' else partition(train,name=='sync')
            idx=c[query];X=train[:-1];Y=train[1:]
            def save(k,p,b):
                p=p[:,idx].clip(0,1)
                err=(p-target)**2
                models[k]=dict(error=err.mean(),on=err[target==1].mean(),off=err[target==0].mean(),
                    lower=c.tolist(),upper=b[c].tolist(),devices=m.same(c,d),families=m.same(b[c],family[d]),samples=p[:4].round(5).tolist())
            def fit(k,b):
                P=pool(b)[:,b]
                U=X@P
                h=U-U.mean()
                beta=(h*Y).sum()/max((h*h).sum(),1e-10)
                save(k,Y.mean()+beta*(E[test]@P-U.mean()),b)
            fit(name,g)
            if name=='repeat':
                fit('first',np.arange(len(g)));fit('pool',g*0)
                save('prior',np.full((1024,len(g)),Y.mean()),g*0)
            if name in ['repeat','raw']:
                U=X-X.mean(0)
                W=np.linalg.solve(U.T@U+10*np.eye(len(g)),U.T@(Y-Y.mean(0)))
                save('ridge' if name=='repeat' else 'rawRidge',Y.mean(0)+(E[test]-X.mean(0))@W,g*0)
        out.append(dict(n=n,models=models,query=query.tolist(),frames=x[n-2:n+3].tolist(),target=target[:4].tolist()))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,shared=world(i,False),independent=world(i,True)) for i in range(1220,1240)]))
