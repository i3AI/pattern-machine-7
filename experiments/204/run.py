from pathlib import Path
import numpy as np,json,math
here=Path(__file__).resolve().parent
def run(seed):
    r=np.random.default_rng(seed);N=16384;L=r.integers(1,5,N);c=r.integers(2,size=N);end=L.cumsum()-1;start=end-L+1
    n=end[-1]+1;u=r.integers(2,size=n);y=r.integers(2,size=n);perm=r.permutation(36)
    s=np.full(n,8);s[start]=2*(L-1)+c;s=perm[4*s+r.integers(4,size=n)]
    preferred=c^np.bitwise_xor.reduceat(u,start)^u[end]^1
    y[end]=(preferred==u[end])^(r.random(N)<.1)
    globalE=np.zeros((n,7));localE=np.zeros((n,7));prob=np.full((n,7,2),.5);suffix=np.full((n,2),.5)
    hist={};actions=0;ctx=0
    for t,(x,a,b) in enumerate(zip(s.tolist(),u.tolist(),y.tolist())):
        ctx=((ctx%72**5)*36+x)*2
        if t>=5:
            for j in [0,1]:
                count,yes=hist.get(ctx+j,(0,0));suffix[t,j]=(yes+.5)/(count+1)
            count,yes=hist.get(ctx+a,(0,0));hist[ctx+a]=(count+1,yes+b)
        ctx+=a
    for h in range(1,7):
        count=[[0,0] for _ in range(36*2**h)];e=[0.]*36;g=0.;actions=0;mask=2**h-1
        for t,(x,a,b) in enumerate(zip(s.tolist(),u.tolist(),y.tolist())):
            actions=(actions*2+a)&mask
            if t<h-1:continue
            z=int(s[t-h+1]);key=(z<<h)+(actions&~1)
            globalE[t,h]=g;localE[t,h]=e[z]
            for j in [0,1]:
                total,yes=count[key+j];prob[t,h,j]=(yes+.5)/(total+1)
            p=prob[t,h,a];gain=math.log(2*(p if b else 1-p));g+=gain;e[z]+=gain
            count[key+a][0]+=1;count[key+a][1]+=b
    def mix(E):
        w=np.exp(E-E.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
        return np.einsum('ij,ijk->ik',w,prob)
    given=prob[:,0].copy();given[end]=prob[end,L]
    ids=np.r_[np.arange(4),[np.where(L==i)[0][-1] for i in range(1,5)]];ii=end[ids]
    out=dict(seed=seed,models={},length=L[ids],events=ids,symbols=[s[max(0,t-5):t+1] for t in ii],buttons=[u[max(0,t-5):t+1] for t in ii],observed=y[ii],preferred=preferred[ids],lagp=prob[ii],evidence=localE[ii],globalEvidence=globalE[ii],suffixCells=len(hist))
    for k,F in dict(local=mix(localE),globalMix=mix(globalE),one=prob[:,1],four=prob[:,4],six=prob[:,6],suffix=suffix,given=given).items():
        observed=F[np.arange(n),u];loss=-np.log(np.where(y,observed,1-observed));ok=F[end].argmax(1)==preferred
        m=dict(q=F[ii],loss=loss.mean())
        for tag,ix in [('early',np.arange(4096)),('late',np.arange(N-4096,N))]:
            v=ix;idx=np.arange(start[v[0]],end[v[-1]]+1)
            m[tag]=dict(success=.1+.8*ok[v].mean(),bylength=[.1+.8*ok[v[L[v]==j]].mean() for j in range(1,5)],loss=loss[idx].mean(),error=abs(F[end[v]]-(.1+.8*(preferred[v,None]==np.arange(2)))).mean())
        out['models'][k]=m
    out['lag']=[(localE[end[v]].argmax(1)==L[v]).mean() for v in [slice(4096),slice(-4096,None)]]
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10600,10620)],default=lambda x:x.tolist(),allow_nan=False))
