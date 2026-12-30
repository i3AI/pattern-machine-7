import numpy as np,json
from pathlib import Path
def group(X,cut):
    A=X/np.maximum(np.linalg.norm(X,axis=0),1e-9)
    c=np.arange(X.shape[1])
    for i,j in zip(*np.where(np.triu(A.T@A>=cut,1))):c[c==c[j]]=c[i]
    return np.unique(c,return_inverse=True)[1]
def same(a,b):
    return int(np.array_equal(a[:,None]==a,b[:,None]==b))
def world(seed,null=False):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(48);dev=perm//4
    src=np.arange(12) if null else np.arange(12)//4
    def signs(d,p):return 1.-2*(rng.random((2561,d))<p)
    latent=signs(12,.05).cumprod(0)*rng.choice([-1,1],12)
    devices=latent[:,src]*signs(12,.18)
    x=devices[:,dev]*signs(48,.15)
    out=[]
    for n in [128,512,2048]:
        F=x[:n];X=F[:-1];Y=F[1:]
        first=group(F,.27)
        Z=F@np.eye(first.max()+1)[first]/np.bincount(first)
        last=group(Z,.27)[first]
        direct=group(Y.T@X,.50)
        codes=dict(first=first,repeat=last,direct=direct,given=src[dev],pool=dev*0)
        pred={k:np.zeros((512,4)) for k in [*codes,'ridge','detail','half']}
        inp=x[n:n+512].copy()
        y=np.zeros_like(pred['ridge'])
        ids=[]
        for d in range(12):
            test=np.arange(d,512,12)
            mask=dev==d;cols=np.where(mask)[0];ids.append(cols.tolist())
            inp[np.ix_(test,cols)]=0
            y[test]=x[test+n+1][:,cols]
            def regress(m,t):
                A=X[:,m]
                w=np.linalg.solve(A.T@A+10*np.eye(m.sum()),A.T@Y[:,t])
                return inp[test][:,m]@w
            pred['ridge'][test]=regress(~mask,cols)
            for j,t in enumerate(cols):
                for name,c in codes.items():
                    m=(~mask)&(c==c[t])
                    if not m.any():continue
                    v=X[:,m].mean(1)
                    pred[name][test,j]=inp[test][:,m].mean(1)*(v@Y[:,t])/max(1e-12,v@v)
                    if name=='repeat':pred['detail'][test,j]=regress(m,t)
        assert (inp==0).sum()==2048
        def stats(z):
            p=(1+z.clip(-1,1))/2
            return dict(error=((p-(y+1)/2)**2).mean(),samples=p[:12].round(5).tolist())
        out.append(dict(n=n,devices=same(first,dev),sources=same(last,src[dev]),flat=same(direct,src[dev]),
            maps={k:v.tolist() for k,v in codes.items()},models={k:stats(v) for k,v in pred.items()},
            input=inp[:12].astype(int).tolist(),target=((y[:12]+1)/2).astype(int).tolist(),ids=ids))
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,shared=world(i),independent=world(i,True)) for i in range(1160,1180)]))
