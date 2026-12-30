from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'280/run.py'));counts=base['counts'];merge=base['merge']
def cluster(Q,K,start):
    entropy=(Q*np.log2(Q)).sum(1)
    centers=[Q[start]]
    while len(centers)<K:
        worst=(entropy-(Q@np.log2(centers).T).max(1)).argmax()
        centers.append(Q[worst])
    centers=np.array(centers)
    old=None
    for _ in range(30):
        g=(Q@np.log2(centers).T).argmax(1)
        if np.array_equal(g,old):break
        old=g
        for j in range(K):
            if (g==j).any():centers[j]=Q[g==j].mean(0)
    return np.unique(g,return_inverse=True)[1]
def run(seed):
    rng=np.random.default_rng(seed);M,names,walls=base['world'](rng)
    N=131072;L=32768
    x=np.empty(N+2*L+1,int);x[0]=rng.integers(256)
    for i,a in enumerate(rng.integers(4,size=len(x)-1)):x[i+1]=M[x[i],a]
    C=counts(x[:N],x[1:N+1],256,256);freq=C.sum(1)
    F=merge(C);a=F[x[:N+1]];V=max(F)+1
    G=merge(counts(a[:-1],a[1:],V,V))[F];K=max(G)+1
    P=C/np.maximum(freq[:,None],1);P[freq==0]=(freq+1)/(freq.sum()+256)
    def forecast(h):return .99*np.linalg.matrix_power(P,h)+.01/256
    T=counts(np.repeat(np.arange(256),4),M.flatten(),256,256)/4
    maps={'repeat':G,'continue':merge(C,K),'power':cluster(forecast(128),K,freq.argmax()),'short':cluster(forecast(8),K,freq.argmax()),'individual':np.arange(256)}
    out={};test=x[N+L+1:]
    for h in (32,128,512):
        Q=forecast(h);truth=np.linalg.matrix_power(T,h)
        u=test[:-h];y=test[h:];models={}
        for k,g in maps.items():
            H=np.eye(max(g)+1)[g];q=(H.T@Q)/H.sum(0)[:,None]
            assert np.allclose(q.sum(1),1)
            p=q[g[u],y]
            models[k]=dict(loss=-np.log2(p).mean(),risk=-(truth*np.log2(q[g])).sum()/256,pred=q[g[u[::8192]]])
        out[h]=dict(start=u[::8192],end=y[::8192],models=models)
    delta=[o['models']['repeat']['risk']-o['models']['power']['risk'] for o in out.values()]
    return dict(seed=seed,maps=maps,K=K,walls=walls,names=names,out=out,win=delta[1]>=.05 and max(delta[0],delta[2])>=.05,close=max(delta)<=.05)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28100,28120)],default=lambda x:x.tolist(),allow_nan=False))
