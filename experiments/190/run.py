from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'189/run.py'));b=prev['b'];a=prev['a']
def identity(P):return b['cluster'](abs(P[:,None]-P[None,:]).sum(-1).max(-1)/2)
def assess(c,u,m):
    cut=3*len(u)//4;n=m.max()+1;x=m[c];T=np.full((n,2,n),.5)
    np.add.at(T,(x[:cut],u[:cut]),np.eye(n)[x[1:cut+1]])
    base=T.sum(0)-.5*(n-1);base/=base.sum(-1,keepdims=True);T/=T.sum(-1,keepdims=True)
    i=x[cut:-1];j=x[cut+1:];v=u[cut:]
    gain=np.log(T[i,v,j]/base[v,j]).mean()
    effect=abs(T[:,0]-T[:,1]).sum(-1)[i].mean()/2
    return dict(n=n,gain=gain,effect=effect,passed=bool(1<n<len(m) and gain>0 and effect>.01))
def choose(c,u):
    k=3*len(u)//4;P=a['trans'](c[:k+1],u[:k])
    maps=[identity(P),b['unit'](P)[0]]
    scores=[assess(c,u,m) for m in maps]
    ix=max((i for i,t in enumerate(scores) if t['passed']),key=lambda i:scores[i]['n'],default=2)
    return (maps+[np.arange(len(P))])[ix],maps,dict(choice=ix,scores=scores)
def run(seed):
    r=np.random.default_rng(seed);true,phys,states=b['a']['a']['dynamics']()
    true[:,1]=true[:,0];true[:,0]=np.eye(28)[phys]@np.eye(28)[phys].T/2
    d=np.array([min(abs(i-j),8-abs(i-j))-1 for i,j in states])
    u=r.integers(2,size=131072);z=np.empty(len(u)+1,int);z[0]=r.integers(56)
    cdf=true.cumsum(2)
    for j,(button,h) in enumerate(zip(u,r.random(len(u)))):z[j+1]=cdf[z[j],button].searchsorted(h)
    c,test,X=prev['encode'](r,z);once,(name,persist),s1=choose(c,u);upper,_,s2=choose(once[c],u)
    twice=upper[once];k=3*len(u)//4
    def more(m):return identity(a['trans'](m[c[:k+1]],u[:k]))[m]
    def components(button):
        g=np.arange(c.max()+1)
        for i,j in np.unique(np.stack((c[:-1][u==button],c[1:][u==button]),1),axis=0):g[g==g[j]]=g[i]
        return len(np.unique(g))
    counts=[components(t) for t in range(2)];shortcut=prev['shortcut'](c,u^np.argmax(counts))
    support=np.concatenate([r.choice(np.unique(phys[d==t]),2,replace=False) for t in range(4)])
    def correct(m,x):return bool((m[test]==m[test[:,:1]]).all() and b['same'](m[test[:,0]],x))
    out=dict(seed=seed,states=states[:7],models={},support=support,selection=[s1,s2],inputs=X,correct=[correct(once,phys),correct(twice,d)],counts=counts)
    return a['score'](out,true,phys,d,u,z,c,test,support,dict(raw=np.arange(c.max()+1),once=once,twice=twice,persistence=persist,identity=more(name),reverse=more(persist),shortcut=shortcut,distance=None))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9200,9220)],default=lambda x:x.tolist(),allow_nan=False))
