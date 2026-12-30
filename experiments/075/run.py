import numpy as np,json,math
from pathlib import Path
N=65536;L=N+32768
C=range(2,16)
lg=np.array([math.lgamma(i+.5)-math.lgamma(.5) for i in range(L+1)])
lf=np.array([math.lgamma(i+1) for i in range(L+1)])
def history(y):
    return np.convolve(np.r_[np.zeros(8,int),y],2**np.arange(8),'valid')[:-1]
def subset(h,c):
    n=1<<(int(c).bit_length()-1)
    return np.flatnonzero(h%n==c-n)
def fit(y,h,n,bits):
    z=h%(2**bits);v=z[:n]
    t=np.bincount(v,minlength=2**bits)
    k=np.bincount(v,weights=y[:n],minlength=len(t)).astype(int)
    return float((lg[k]+lg[t-k]-lf[t]).sum()),((k+.5)/(t+1))
def background(y,n):
    k=int(y[:n].sum())
    return float(lg[k]+lg[n-k]-lf[n]),(k+.5)/(n+1)
def search(y,h,n):
    score,P=fit(y,h,n,3);out={0:(score,P)}
    for c in C:
        ix=subset(h[:n],c);u=y[ix]
        q,v=fit(u,history(u),len(u),3)
        k=int(y[:n].sum()-u.sum());m=n-len(ix)
        cost=float(lg[k]+lg[m-k]-lf[m])
        out[c]=(cost+q,v,cost,(k+.5)/(m+1),len(ix))
    return out
def world(seed,condition):
    rng=np.random.default_rng(seed)
    a=int(rng.integers(8))+8;b=int(rng.integers(4))+4
    y=np.zeros(L,int);p=np.full(L,.5);outer=np.zeros(L,bool);inner=outer.copy()
    x=u=v=0
    for i,r in enumerate(rng.random(L)):
        outer[i]=x+8==a;inner[i]=outer[i] and u+4==b
        if outer[i]:p[i]=.5 if condition=='quiet' else .75
        if inner[i] and condition!='control':p[i]=.9 if v.bit_count()%2 else .1
        z=y[i]=int(r<p[i])
        if inner[i]:v=(v*2+z)%8
        if outer[i]:u=(u*2+z)%4
        x=(x*2+z)%8
    h=history(y)
    assert np.array_equal(subset(h,a),np.where(outer)[0])
    assert np.array_equal(subset(history(y[outer]),b),np.where(inner[outer])[0])
    top=search(y,h,N);best=max(top,key=lambda k:top[k][0])
    pairs={(k,0):q[0] for k,q in top.items()}
    child={}
    for k in C:
        ix=subset(h[:N],k);data=y[ix]
        child[k]=search(data,history(data),len(data))
        for j in C:pairs[k,j]=top[k][2]+child[k][j][0]
    greedy=(best,max(child[best],key=lambda k:child[best][k][0]) if best else 0)
    direct=max(pairs,key=pairs.get)
    assert pairs[direct]>=pairs[greedy]-1e-7
    ix=np.where(inner&(np.arange(L)>=N))[0]
    demo=np.r_[ix[:5],N,N+1]
    def score(path,depth=3):
        k,j=path
        if k==0:
            q=fit(y,h,N,depth)[1][h%(2**depth)]
        else:
            q=np.full(L,top[k][3])
            m=subset(h,k);z=y[m];hist=history(z)
            if j:
                q[m]=child[k][j][3]
                ii=subset(hist,j)
                q[m[ii]]=child[k][j][1][history(z[ii])%8]
            else:q[m]=fit(z,hist,top[k][4],depth)[1][hist%(2**depth)]
        return dict(path=path,exact=int(path==(a,b)),error=((q[N:]-y[N:])**2).mean(),
            distance=((q[ix]-p[ix])**2).mean(),samples=q[demo].round(6).tolist())
    models=dict(greedy=score(greedy),first=score((best,0)),direct=score(direct),raw=score((0,0),8),
                outer=score((a,0),8),given=score((a,b)),ordinary=score((0,0)))
    examples=[]
    for t in demo:
        examples.append(dict(t=int(t),input=y[t-192:t].tolist(),outer=y[:t][outer[:t]][-12:].tolist(),
            inner=y[:t][inner[:t]][-8:].tolist(),actual=int(y[t]),truth=p[t]))
    return dict(key=[a,b],models=models,examples=examples,events=len(ix),greedyTicks=N+(top[best][4] if best else 0),
        directTicks=N+sum(top[k][4] for k in C),scores=[top[k][0] for k in top],childScores=[v[0] for v in child[best].values()] if best else [])
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,**{k:world(i,k) for k in ['visible','quiet','control']}) for i in range(1460,1480)]))
