from pathlib import Path
import numpy as np,json
def block(g):
    A=np.eye(g.max()+1)[g];return A/A.sum(0)
def cluster(X,L):
    A=X-X.mean(0);p=A[:len(A)-L].T@A[L:]
    p=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12);S=p@p.T
    g=np.arange(len(p));wt=np.ones(len(p));np.fill_diagonal(S,-np.inf)
    while len(S)>1 and S.max()>=.85:
        a,b=sorted(divmod(int(S.argmax()),len(S)))
        h=(wt[a]*S[a]+wt[b]*S[b])/(wt[a]+wt[b]);S[a]=h;S[:,a]=h;S[a,a]=-np.inf
        wt[a]+=wt[b];wt=np.delete(wt,b);S=np.delete(np.delete(S,b,axis=0),b,axis=1)
        g[g==b]=a;g[g>b]-=1
    return g
def f1(g,t):
    a,b=[np.triu(x[:,None]==x,1) for x in (g,t)]
    return 2*(a&b).sum()/(a.sum()+b.sum())
def run(seed):
    r=np.random.default_rng(seed);ix=r.permutation(48);part=ix//4;device=ix//12;bundle=ix%4
    def process(n,rho):
        a=r.normal(size=(1536,n))
        for j in range(1,len(a)):a[j]=rho*a[j-1]+np.sqrt(1-rho*rho)*a[j]
        return a
    d=process(4,.985)[:,device];p=process(12,.55)[:,part]
    X=d+1.6*p+r.normal(size=d.shape);J=2*r.normal(size=(1536,4))[:,bundle]
    expected=(.985**16*d+1.6*.55**16*p)[1024:-16]
    out=dict(seed=seed,device=device,part=part,bundle=bundle,expected=expected[:16])
    for name,x in [('clean',X),('distracted',X+J)]:
        train=x[:1024];test=x[1024:-16];target=x[1040:]
        first=cluster(train,1);still=cluster(train,0)
        smooth=np.lib.stride_tricks.sliding_window_view(train,8,axis=0).mean(2)
        maps=dict(repeat=cluster(train@block(first),16)[first],direct=cluster(train,16),same=cluster(train@block(first),1)[first],still=cluster(train@block(still),0)[still],smooth=cluster(smooth,16),first=first,pooled=np.zeros(48,int),given=device)
        a=train[:-16];b=train[16:];ac=a-a.mean(0);bc=b-b.mean(0)
        def fit(g):
            if g is None:
                W=np.zeros((48,48));cov=ac.T@ac+10*np.eye(48);cross=ac.T@bc
                for j in range(48):
                    mask=np.arange(48)!=j;W[mask,j]=np.linalg.solve(cov[mask][:,mask],cross[mask,j])
            else:
                W=(g[:,None]==g).astype(float);np.fill_diagonal(W,0);W/=np.maximum(W.sum(0),1)
                z=ac@W;W*=((z*bc).sum(0)/np.maximum((z*z).sum(0),1e-10))
            assert not np.diag(W).any()
            return (test-a.mean(0))@W+b.mean(0),W
        models={}
        for key,g in {**maps,'ridge':None}.items():
            y,W=fit(g)
            models[key]=dict(group=g,part=f1(g,part) if g is not None else None,device=f1(g,device) if g is not None else None,exact=bool(f1(g,device)==1) if g is not None else None,mse=((y-expected)**2).mean(),observed=((y-target)**2).mean(),outputs=y[:16],weights=W)
        out[name]=dict(models=models,inputs=test[:16],actual=target[:16],first=first,still=still)
    return out
if __name__=='__main__':
    (Path(__file__).with_name('results.json')).write_text(json.dumps([run(i) for i in range(5300,5320)],default=lambda a:a.tolist(),allow_nan=False))
