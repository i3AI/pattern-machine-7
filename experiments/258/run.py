from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
src=runpy.run_path(str(here.parent/'257/run.py'));base=src['src'];L=4096
def future(P,r):return np.linalg.matrix_power((1-r)*P[:,0]+r*P[:,1],3)
def run(seed,j,P):
    rng=np.random.default_rng([seed,j]);n=len(P);s=rng.permutation(n);P=P[s][:,:,s]
    C,_=base['sample'](P,rng);B=base['estimate'](C)[0];prior=C.sum((1,2))/C.sum()
    rates=np.repeat([.5,.9,.5],2048);N=L+len(rates);X=np.empty(N+1,int);X[0]=rng.integers(n)
    a=(rng.random(N)<np.r_[np.full(L,.5),rates]).astype(int)
    b=np.empty((N,8),int);post=np.zeros((N,n));p=prior
    for i in range(N):
        x=X[i];t=rng.choice(n-1,7,replace=False);t+=t>=x;b[i]=rng.permutation(np.r_[t,x])
        v=p[b[i]]
        if not v.sum():v=prior[b[i]]
        post[i,b[i]]=v/v.sum()
        p=post[i,b[i]]@B[b[i],a[i]]
        X[i+1]=rng.choice(n,p=P[x,a[i]])
    A=(post@B.reshape(n,-1)).reshape(N,2,n)
    def fit(r):
        d=future(B,r);M=np.concatenate([B,B@d],1).reshape(n,-1)
        c=src['countcenters'](A[:L],A[:L]@d);v=c.reshape(8,-1)
        return c,M@v.T,(v*v).sum(1),d
    initial=fit(.5)
    y=rng.random((n,32));blocks=[]
    for t in range(12):
        start=L+512*t;I=np.arange(start,start+509);J=np.arange(len(I))
        rate=rates[start-L];est=a[start-512:start].mean() if t else .5
        actual=P@future(P,rate)@y;truth=actual[X[I]];best=truth.max(1)
        M={};ids=b[I];weights=np.take_along_axis(post[I],ids,axis=1)
        for k,r in [('fixed',.5),('read',est),('refit',est),('full',est),('informedRead',rate),('informedRefit',rate)]:
            if k=='full':
                z=None;short=A[I];long=short@future(B,r)
            else:
                c,W,bias,d=fit(r) if k.lower().endswith('refit') else initial
                z=(bias-2*(weights[:,None,:]@W[ids])[:,0]).argmin(1)
                dist=src['d2'](np.concatenate([A[I],A[I]@d],1).reshape(len(I),-1),c.reshape(8,-1))
                assert np.max(dist[J,z]-dist.min(1))<=1e-10
                short=c[z,:2];long=short@future(B,r) if k.lower().endswith('read') else c[z,2:]
                if k.lower().endswith('read'):assert np.allclose(c[z,2:],short@d)
            val=long@y;act=val.argmax(1);gap=best-truth[J[:,None],act,np.arange(32)]
            def loss(v,h):
                q=v[J,a[I]];assert np.allclose(q.sum(1),1)
                return ((q*q).sum(1)+1-2*q[J,X[I+h]]).mean()
            M[k]=dict(early=loss(short,1),loss=loss(long,4),regret=gap.mean(),code=None if z is None else z[0],values=val[0,:,0],one=short[0,a[start]],four=long[0,a[start]])
        blocks.append(dict(rate=rate,estimate=est,models=M,names=b[start],posterior=weights[0],action=a[start],state=X[start],one=X[start+1],four=X[start+4],truth=truth[0,:,0]))
    def late(k,s):
        return np.mean([[row['models'][k][v] for v in ['early','loss','regret']] for row in blocks[4*s+1:4*s+4]],axis=0)
    out=dict(blocks=blocks,goal=y[:,0])
    def gain(d):return d[1]>=.005 and d[2]>=.002
    def near(d):return d[1]<=.005 and d[2]<=.002
    for tag,k,l in [('','read','refit'),('true','informedRead','informedRefit')]:
        f=late('fixed',1);x=late(k,1);z=late(l,1);ret=late(k,2)-late(l,2)
        out[tag+'keep']=bool(gain(f-x) and near(x-z) and near(ret))
        out[tag+'revise']=bool(gain(x-z) and z[0]<=x[0]+.01 and near(-ret))
    return out
if __name__=='__main__':
    worlds=list(base['base']['worlds']())
    rows=[dict(seed=i,**{name:run(i,j,P) for j,(name,P,g) in enumerate(worlds)}) for i in range(15800,15820)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
