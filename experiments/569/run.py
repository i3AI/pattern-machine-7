from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r569.parts import Parts
old=importlib.import_module('experiments.568.run')
def train(k,n,j):
    x,y,f,i,s,eps,v,noise,q=old.setup(k,n,int(j==1))
    if j==2:
        rng=np.random.default_rng([566,k,n])
        rng.normal(size=x.shape);rng.normal(size=(32,32))
        Q=np.linalg.qr(rng.normal(size=(8,8)))[0]
        delta=old.setup(k,n,1)[1][:,8:]-y[:,8:]
        y[:,8:]+=delta@Q[4:].T@Q[4:]
    r=old.Relay(len(x),f);L=n*12;state=np.zeros(16);pairs=[]
    for t in range(L+33):
        if t>=8:state=.9*state+s[t-8]*y[i[t-8]]
        if t<=L:
            r.tick(t,s[t-1]*x[i[t-1]]+eps[t-1] if t else None,v[t-8] if t>=8 else None)
            if t<L:r.press(t,i[t],s[t],s[t]*x[i[t]])
            else:
                r.refresh();second=Parts(old.Second(r.B[0],f,len(x)))
        else:
            r.a[i[t-1]]+=1;r.A[i[t-1]]+=x[i[t-1]]+s[t-1]*eps[t-1]
        if L+8<=t<L+32:
            l=t-8
            second.observe(t,pairs[l-L],i[l],s[l],s[l]*y[i[l],8:]+noise[l-L])
        if L<=t<L+24:
            pairs.append(s[t]*r.A[i[t]]/(r.a[i[t]]+1.1))
            second.issue(t,pairs[-1])
    second.finish()
    return second,r.A,r.a,state,x,y,(i[-7:]+1)*s[-7:],eps[L+32:],q
def run(k,n,j,refs):
    d=train(k,n,j);paths=[old.play(d,n,l) for l in range(7)]
    if j<2:
        ref=refs[(2*j+int(n==192))*12+k]
        for a,b in [(4,0),(5,1),(6,5)]:
            assert paths[a]['actions']==ref['paths'][b]['actions']
            np.testing.assert_allclose(paths[a]['cost'],ref['paths'][b]['cost'])
    c=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,condition=j,paths=paths,cost=c,rank=d[0].rank,errors=d[0].errors,P=d[0].P,win=[c[2,0]<c[2,h] for h in (1,2,3)])

def estimate(rows):
    draws=np.random.default_rng([569,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,4,5,6]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    refs=json.loads((here.parent/"568/results.json").read_text())
    rows=[run(k,n,j,refs) for j in [0,1,2] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

