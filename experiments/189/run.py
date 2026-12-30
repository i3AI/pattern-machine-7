from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
b=runpy.run_path(str(here.parent/'188/run.py'));a=b['a'];unit=b['unit']
def encode(r,z):
    S=r.choice([-1.,1.],size=(56,80));ix=np.r_[z,np.repeat(np.arange(56),64)]
    X=r.normal(0,.25,(len(ix),80));X+=S[ix];example=X[len(z)::64][:7].copy()
    X/=np.linalg.norm(X,axis=1)[:,None];C=np.empty((128,80));n=0
    for x in X[:4096]:
        if n<128 and (not n or (C[:n]@x).max()<.6):C[n]=x;n+=1
    g=(X@C[:n].T).argmax(1)
    return g[:len(z)],g[len(z):].reshape(56,64),example
def shortcut(c,u):
    m=np.arange(c.max()+1)
    for i,j in np.unique(np.stack((c[:-1][u==0],c[1:][u==0]),1),axis=0):m[m==m[j]]=m[i]
    m=np.unique(m,return_inverse=True)[1];P=a['trans'](m[c],u)[:,1]
    v=P.diagonal();s=b['cluster'](abs(v[:,None]-v[None,:]));y=[np.eye(s.max()+1)[s]]
    for _ in range(6):y.append(P@y[-1])
    y=np.stack(y,1);return b['cluster'](abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2)[m]
def fit(c,u):
    P=a['trans'](c,u);once,_,s1=unit(P);Q=a['trans'](once[c],u);upper,_,s2=unit(Q)
    return P,Q,once,upper[once],[s1,s2]
def run(seed):
    r=np.random.default_rng(seed);true,phys,states,d=b['dynamics'](r)
    u=r.integers(2,size=131072);z=np.empty(len(u)+1,int);z[0]=r.integers(56)
    cdf=true.cumsum(2)
    for j,(button,h) in enumerate(zip(u,r.random(len(u)))):z[j+1]=cdf[z[j],button].searchsorted(h)
    c,test,X=encode(r,z);P,Q,once,twice,sizes=fit(c,u);_,_,o,t,_=fit(z,u)
    support=np.concatenate([r.choice(np.unique(phys[d==k]),2,replace=False) for k in range(4)])
    ids=test[:7,0];ii=once[ids]
    def correct(m,x):return bool((m[test]==m[test[:,:1]]).all() and b['same'](m[test[:,0]],x))
    out=dict(seed=seed,states=states[:7],models={},support=support,sizes=sizes,inputs=X,correct=[correct(once,phys),correct(twice,d)],clean=[b['same'](o,phys),b['same'](t,d)],symbols=correct(np.arange(len(P)),np.arange(56)),persistence=P[ids,:,ids],upper=Q[ii,:,ii])
    return a['score'](out,true,phys,d,u,z,c,test,support,dict(raw=np.arange(len(P)),once=once,twice=twice,shortcut=shortcut(c,u),distance=None))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9100,9120)],default=lambda x:x.tolist(),allow_nan=False))
