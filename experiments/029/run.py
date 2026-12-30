"""Shared sensory outcomes at either level of a hierarchy."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouping',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
group,norm,quality=prev.group,prev.norm,prev.quality
conditions=dict(clean=(0,0),a40=(.4,0),a60=(.6,0),b40=(0,.4),b60=(0,.6),both=(.4,.4))

from functools import lru_cache

@lru_cache(None)
def lookup(d):
    n=np.arange(1536)
    return np.r_[0.,np.cumsum(np.log(n+1/d))],np.r_[0.,np.cumsum(np.log(n+1.))]

def evidence(x):
    counts,total=lookup(x.shape[-1])
    return counts[x].sum(-1)-total[x.sum(-1)]

def merge(h):
    m=h.astype(int)
    assert np.array_equal(m,h)
    n=len(m)
    active=m.sum(1)>0
    code=np.arange(n)
    value=evidence(m)
    gain=np.full((n,n),-np.inf)
    i,j=np.triu_indices(n,1)
    ok=active[i]&active[j]
    i,j=i[ok],j[ok]
    gain[i,j]=evidence(m[i]+m[j])-value[i]-value[j]
    while gain.max()>1e-10:
        i,j=np.unravel_index(gain.argmax(),gain.shape)
        m[i]+=m[j]
        active[j]=False
        code[code==j]=i
        gain[:,j]=gain[j,:]=-np.inf
        value[i]=evidence(m[i])
        k=np.flatnonzero(active&(np.arange(n)!=i))
        gain[np.minimum(i,k),np.maximum(i,k)]=evidence(m[i]+m[k])-value[i]-value[k]
    return np.unique(code,return_inverse=True)[1]

def check():
    v=np.zeros(4,dtype=int)
    loss=0.
    for k in [0,1,1,2,0,1,1,3]:
        loss+=np.log((v[k]+.25)/(v.sum()+1))
        v[k]+=1
    assert np.isclose(evidence(v),loss)
    assert len(set(merge(np.array([[10,0,0],[10,0,0],[0,10,0]]))))==2
check()
def run(seed):
    rng=np.random.default_rng(seed)
    pics=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    reg=place//4
    slot=rng.permutation(4)
    train,test=[ids.reshape(4,4,4)[:,s].flatten() for s in [slot[:2],slot[2:]]]
    assert not set(place[test])&set(place[train])
    lamp=rng.permutation(4)[reg]
    A=(place[None,:]==(place[:,None]+1)%16)/4
    B=((reg[None,:]==(reg[:,None]+1)%4)&((np.argsort(ids.flatten())%4)[None,:]==place[:,None]%4))/4
    streams=[]
    for mechanism in [A,B]:
        x=rng.integers(64,size=(48,32))
        y=np.array([rng.choice(64,p=mechanism[i]) for i in x.flat]).reshape(x.shape)
        streams.append((x,y,rng.random(x.shape),rng.integers(64,size=x.shape)))
    c=np.zeros((64,4))
    for row in rng.choice(train,size=(48,16)):
        c*=.9
        np.add.at(c,(row,lamp[row]),1)
    def counts(stream,e,n):
        x,y,r,z=stream
        out=np.zeros((64,64))
        for u,v in zip(x[-n:],np.where(r<e,z,y)[-n:]):
            np.add.at(out,(u,v),1)
        return out
    demo=test[::8]
    def case(e,f):
        ac=counts(streams[0],e,48)
        a=norm(ac)
        b=counts(streams[1],f,8)
        ta=A*(1-e)+e/64
        tb=B*(1-f)+f/64
        def smooth(h):return norm(h+1/h.shape[1])
        def upper(first,mat,fn):
            P=np.eye(max(first)+1)[first]
            h=P.T@mat@P
            model=norm(h) if fn==group else smooth(h)
            code=fn(model if fn==group else h)
            return code[first],dict(input=first[demo].tolist(),output=model[first[demo]].tolist(),actual=(tb[demo]@P).tolist())
        first=merge(ac)
        prior=group(a)
        full=counts(streams[1],f,48)
        learned,u=upper(first,b,merge)
        old,v=upper(prior,b,group)
        oracle,w=upper(place,b,merge)
        longer,z=upper(first,full,merge)
        both,g=upper(prior,full,group)
        scores={}
        for k,code in dict(recent=learned,overlap=old,trueFirst=oracle,longer=longer,both=both,ideal=reg).items():
            h=np.full((max(code)+1,4),.5)
            np.add.at(h,code,c)
            q=norm(h[code])
            scores[k]=dict(**quality(code,reg),acc=(q[test].argmax(1)==lamp[test]).mean(),
                error=1-q[test,lamp[test]].mean(),output=q[demo].tolist(),keys=code[demo].tolist())
        return dict(lower=quality(first,place),scores=scores,examples=dict(
            a=dict(input=demo.tolist(),output=a[demo].tolist(),actual=ta[demo].tolist()),
            predictiveA=dict(input=demo.tolist(),output=smooth(ac)[demo].tolist(),actual=ta[demo].tolist()),
            recent=u,overlap=v,trueFirst=w,longer=z,both=g))
    return dict(seed=seed,images=[f'{v:016b}' for v in pics],test=demo.tolist(),actual=lamp[demo].tolist(),
                **{k:case(*p) for k,p in conditions.items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(540,560)],separators=(',',':'))+'\n')
