from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r536.influence import learn,choose,forecast
base=importlib.import_module('experiments.534.run').world
grid=np.indices((28,28)).transpose(1,2,0)
def world(k):
    r=np.random.default_rng([536,k]);clean=base(k);y=clean.copy()
    def spot():
        d=(grid-r.integers(28,size=2)+14)%28-14
        return .06*np.exp(-(d*d).sum(2)/18)
    effects=np.array([[spot()-spot() for _ in range(8)] for _ in range(2)])
    keys=r.integers(8,size=288);signs,shuffle=r.choice([-1,1],(2,288))
    for i in (0,1):y[1+i*2::4]+=effects[i,keys]*signs[:,None,None]
    return y,clean,effects,keys,signs,shuffle
def questions(k,j):
    r=np.random.default_rng([536,k,j,9])
    d=(grid-r.integers(28,size=(2,128,1,1,2)))%28
    a=(d<7).all(-1).astype(float)
    return (a-np.roll(a,14,-1))/49
def run(k):
    y,clean,E,keys,signs,shuffle=world(k)
    ref=dict(forecast(clean,k));errors=[];samples=[];loss=[];vis=[];fail=None;bad=-1
    for t,m,f,g in learn(y,k,keys,signs,shuffle):
        if m is None:
            if t%24<23:
                p=np.stack([f,g,ref[t]]);target=np.stack([y[t+1],y[t+1],clean[t+1]])
                vis.append(((p-target)**2).mean((1,2)))
            continue
        Q=questions(k,t//192);cases=[]
        for i,q in enumerate(Q):
            maps=np.concatenate([m[:,i],m[:1,1-i],E[i:i+1]])
            acts=choose(maps,q)
            truth=E[i].reshape(8,-1)@q.reshape(128,-1).T
            scores=(acts*truth.T).sum(2)
            regret=scores[-1]-np.vstack([scores[:-1],np.zeros(128)])
            cases.append(regret.T)
            def example(l):
                return dict(t=t,i=i,l=int(l),x=y[t],prev=y[t-1],goal=q[l],choices=acts[:,l],scores=scores[:,l],maps=maps,prior=np.stack([f[i],g[i]]),actual=clean[t+1+2*i],visual=p,observed=target,visinput=np.stack([y[t-4:t-2],clean[t-4:t-2]]))
            if t in (192,960):samples.append(example(0))
            l=regret[0].argmax()
            if regret[0,l]>bad:bad=regret[0,l];fail=example(l)
        loss.append(cases)
    a=np.array(loss);v=np.array(vis).reshape(6,88,3)
    cost=np.concatenate([u.mean((0,2)) for u in [a,a[:1],a[1:]]])
    return dict(seed=k,cost=cost,loss=a,vision=[v[2+k%2::2].mean((0,1)),v[3-k%2::2].mean((0,1))],raw=vis,samples=samples+[fail],win=cost[:2,0]<cost[:2,1])
def estimate(rows):
    idx=np.random.default_rng([536,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows]);v=np.array([r['vision'] for r in rows])
    return dict(cost=c.mean(0),vision=v.mean(0),effects=[[[stat(a-x[:,j]) for a in x.T] for j in (0,1)] for x in c.transpose(1,0,2)],retention=[[stat(100*(1-x[:,0]/a)) for a in x.T] for x in v.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
