import importlib.util,json
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'043/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P[:3]
V=np.arange(16)
first=2*P[:,V//4]+P[:,V%4]
flat=np.array([[int(j&i).bit_count()%2 for i in V] for j in range(1,16)])
def fit(x,y,a,maps):
    n=maps.max()+1
    K=len(maps)
    counts=np.zeros((K,2*n**3,n))
    loss=np.zeros((len(x),K))
    u=maps[:,x]
    idx=((a[None,:,None]*n+np.roll(u,1,2))*n+u)*n+np.roll(u,-1,2)
    labels=maps[:,y]
    row=np.arange(K)[:,None]
    one=np.eye(n)
    for i in range(len(x)):
        ids=idx[:,i];target=labels[:,i]
        freq=counts[row,ids]+.5
        diff=freq/freq.sum(2,keepdims=True)-one[target]
        loss[i]=(diff**2).sum(2).mean(1)/2
        np.add.at(counts,(row,ids,target),1)
    j=int(loss.mean(0).argmin())
    late=loss[-64:].mean(0)
    return dict(choice=j,passed=np.flatnonzero(late<=.02).tolist(),late=late.tolist(),
        loss=loss.mean(0).tolist(),seen=int((counts[j].sum(1)>0).sum())),counts[j].argmax(1)
def world(seed,kind):
    rng=np.random.default_rng(seed+10000*['unique','both','stop'].index(kind))
    h=int(rng.integers(3))
    g,k=map(int,rng.permutation(3)[:2])
    encode=np.argsort(2*P[g]+P[k])
    paintmap=np.stack([np.where(first[h]==i)[0] for i in range(4)])
    def paint(z):return paintmap[z,rng.integers(4,size=z.shape)]
    def binary():
        a=m.rule(rng)
        b=m.rule(rng)
        while np.array_equal(a,b):b=m.rule(rng)
        return np.r_[a,b]
    A,B=binary(),binary()
    extra=rng.integers(2,size=128)
    rand=rng.integers(4,size=128)
    def step(z,a):
        ix=m.ix(z,a,4)
        if kind=='stop':return rand[ix]
        left=A[m.ix(P[g,z],a,2)]
        right=B[m.ix(P[k,z],a,2)] if kind=='both' else extra[ix]
        return encode[2*left+right]
    z=rng.integers(4,size=(512,12))
    a=rng.integers(2,size=512)
    x,y=paint(z),paint(step(z,a))
    f,t=fit(x,y,a,first)
    F=first[f['choice']]
    second,u=fit(F[x],F[y],a,P)
    d,v=fit(x,y,a,flat)
    raw,w=fit(x,y,a,V[None])
    lamps=P[[g,k] if kind=='both' else [g]]
    cal=rng.integers(16,size=64)
    init=rng.integers(4,size=(512,12))
    test=paint(init)
    actions=rng.integers(2,size=(512,4))
    actual=init
    for b in actions.T:actual=step(actual,b)
    assert np.array_equal(first[h,test],init)
    out=dict(h=h,g=g,k=k,inputs=test[:4].tolist(),actions=actions[:4].tolist(),actual=actual[:4].tolist(),
             targets=lamps[:,actual[:4]].tolist(),models={})
    for name,p,table,info in [('first',F,t,f),('second',P[second['choice'],F],u,second),('flat',flat[d['choice']],v,d),('raw',V,w,raw)]:
        n=p.max()+1
        state=p[test]
        trace=[]
        for b in actions.T:
            state=table[m.ix(state,b,n)]
            trace.append(state[:4].tolist())
        scores=[]
        for L in lamps:
            counts=np.zeros((n,2))
            np.add.at(counts,(p[cal],L[first[h,cal]]),1)
            read=counts.argmax(1)
            hit=read[state]==L[actual]
            scores.append(dict(acc=hit[:,0].mean(),exact=hit.all(1).mean(),read=read.tolist(),example=read[state[:4]].tolist()))
        out['models'][name]=dict(**info,trace=trace,scores=scores,initial=p[test[:4]].tolist())
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{k:world(i,k) for k in ['unique','both','stop']}) for i in range(840,860)]))
