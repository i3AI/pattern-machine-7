from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def world(rng):
    moves=np.arange(256)[:,None]+np.array([-16,16,-1,1])
    for a in range(16):
        moves[a,0]=a;moves[240+a,1]=240+a
        moves[a*16,2]=16*a;moves[a*16+15,3]=16*a+15
    walls=[]
    def divide(x,y,w,h,d):
        if max(w,h)<6 or (d>=2 and rng.random()<.2):return
        vert=w>h or (w==h and rng.random()<.5)
        cut=rng.integers(3,(w if vert else h)-2);gap=rng.integers(h if vert else w)
        for i in range(h if vert else w):
            if i==gap:continue
            a=(y+i)*16+x+cut-1 if vert else (y+cut-1)*16+x+i
            b=a+(1 if vert else 16);j=3 if vert else 1
            moves[a,j]=a;moves[b,j-1]=b;walls.append([a,b])
        if vert:divide(x,y,cut,h,d+1);divide(x+cut,y,w-cut,h,d+1)
        else:divide(x,y,w,cut,d+1);divide(x,y+cut,w,h-cut,d+1)
    divide(0,0,16,16,0)
    names=rng.permutation(256)
    return names[moves[np.argsort(names)]],names,walls
def counts(a,b,V,W):
    return np.bincount(a*W+b,minlength=V*W).reshape(V,W)
def merge(C,target=None):
    C=C+C.T;np.fill_diagonal(C,0);size=len(C)
    E=C.astype(float)/max(C.sum(),1);v=E.sum(1)
    D=E-np.outer(v,v);g=np.arange(size)
    while len(D)>(target or 1):
        np.fill_diagonal(D,-np.inf)
        i,j=np.unravel_index(D.argmax(),D.shape)
        if target is None and D[i,j]<=1e-15:break
        assert i<j
        D[i]+=D[j];D[:,i]=D[i]
        D=np.delete(np.delete(D,j,0),j,1)
        g[g==j]=i;g[g>j]-=1
    return g
def run(seed):
    rng=np.random.default_rng(seed);M,names,walls=world(rng)
    N=131072;L=32768
    x=np.empty(N+2*L+1,int);x[0]=rng.integers(256)
    for i,a in enumerate(rng.integers(4,size=len(x)-1)):x[i+1]=M[x[i],a]
    C=counts(x[:N],x[1:N+1],256,256)
    F=merge(C);a=F[x[:N+1]];V=max(F)+1
    G=merge(counts(a[:-1],a[1:],V,V))[F];K=max(G)+1
    maps=dict(repeat=G,direct=merge(C,K),first=F,shuffle=rng.permutation(G),raw=np.arange(256))
    prior=(C.sum(1)+1)/(C.sum()+256)
    P=C/np.maximum(C.sum(1,keepdims=True),1);P[C.sum(1)==0]=prior
    T=counts(np.repeat(np.arange(256),4),M.flatten(),256,256)/4
    assert np.array_equal(T,T.T)
    H=np.eye(K)[G];A=np.linalg.matrix_power(T,128)@H
    B=(H.T@A/H.sum(0)[:,None])[G]
    info=(A*np.log2(np.maximum(A,1e-90)/np.maximum(B,1e-90))).sum()/256
    out={}
    for h in [8,128]:
        train=x[N+1:N+L+1];test=x[N+L+1:]
        u=test[:-h];y=test[h:];models={}
        for k in [*maps,'walk']:
            if k=='walk':g=maps['raw'];Q=.99*np.linalg.matrix_power(P,h)+.01/256
            else:
                g=maps[k];Z=counts(g[train[:-h]],train[h:],max(g)+1,256)
                Q=(Z+256*prior)/(Z.sum(1,keepdims=True)+256)
            assert np.allclose(Q.sum(1),1)
            p=Q[g[u],y];r=(Q@H)[g[u],G[y]]
            models[k]=dict(loss=-np.log2(p).mean(),group=-np.log2(r).mean(),pred=Q[g[u[::4096]]],hit=p[::4096])
        out[h]=dict(models=models,start=u[::4096],end=y[::4096])
    z=out[128]['models']
    return dict(seed=seed,names=names,walls=walls,maps=maps,V=V,K=K,info=info,out=out,win=1<K<V<256 and all(z[k]['loss']-z['repeat']['loss']>=.05 for k in ['direct','shuffle','first']),flat=z['walk']['loss']-z['repeat']['loss']>=.05,coverage=(C.sum(1)>0).mean())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28000,28020)],default=lambda x:x.tolist(),allow_nan=False))
