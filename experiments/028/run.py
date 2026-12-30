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
            out*=.9
            np.add.at(out,(u,v),1)
        return out
    demo=test[::8]
    def case(e,f):
        a=norm(counts(streams[0],e,48))
        b=counts(streams[1],f,8)
        ta=A*(1-e)+e/64
        tb=B*(1-f)+f/64
        def eq(p):return np.unique(p.round(9),axis=0,return_inverse=True)[1]
        def upper(first,mat,fn=group):
            P=np.eye(max(first)+1)[first]
            model=norm(P.T@mat@P)
            return fn(model)[first],dict(input=first[demo].tolist(),output=model[first[demo]].tolist(),actual=(tb[demo]@P).tolist())
        first=group(a)
        learned,u=upper(first,b)
        pop,v=upper(group(ta),tb)
        oracle,w=upper(place,b)
        exact,z=upper(eq(ta),tb,eq)
        assert quality(exact,reg)['recall']==quality(exact,reg)['precision']==1
        flat=norm(norm(b)@a)
        scores={}
        for k,code in dict(recent=learned,flat=group(flat),trueFirst=oracle,pop=pop,equality=exact,ideal=reg).items():
            h=np.full((max(code)+1,4),.5)
            np.add.at(h,code,c)
            q=norm(h[code])
            scores[k]=dict(**quality(code,reg),acc=(q[test].argmax(1)==lamp[test]).mean(),
                error=1-q[test,lamp[test]].mean(),output=q[demo].tolist(),keys=code[demo].tolist())
        return dict(lower=quality(first,place),scores=scores,examples=dict(
            a=dict(input=demo.tolist(),output=a[demo].tolist(),actual=ta[demo].tolist()),
            b=dict(input=demo.tolist(),output=norm(b)[demo].tolist(),actual=tb[demo].tolist()),
            composed=dict(input=demo.tolist(),output=flat[demo].tolist(),actual=(tb@ta)[demo].tolist()),
            recent=u,pop=v,trueFirst=w,equality=z))
    return dict(seed=seed,images=[f'{v:016b}' for v in pics],test=demo.tolist(),actual=lamp[demo].tolist(),
                **{k:case(*p) for k,p in conditions.items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(520,540)],separators=(',',':'))+'\n')
