import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.relay_v1 import Unit,bind,fit,tensor

def run(seed):
    g=np.random.default_rng(seed)
    n=7168
    labels=np.vstack([np.column_stack([g.permutation(np.repeat([-1,1],1024)),np.ones(2048)]),np.array([[-1,-1],[-1,1],[1,-1]])[g.integers(3,size=3072)],np.ones((2048,2))])
    assert not np.any((labels[2048:5120]>0).all(1))
    def device(sign):
        u=sign[:,None]*g.uniform(.2,1,(n,2))
        x=np.column_stack([u,g.normal(size=(n,6))])@np.linalg.qr(g.normal(size=(8,8)))[0]+g.normal(0,.025,(n,8))
        return x,1+.6*u
    x,a=device(labels[:,0]);z,b=device(labels[:,1])
    f=g.uniform(-1,1,(n,2));actual=f*a
    first=actual+g.normal(0,.03,(n,2))
    y=(actual@np.array([[1,1],[-1,1]])/np.sqrt(2))*b+g.normal(0,.03,(n,2))
    train=slice(0,2048);test=slice(3072,None)
    obvious=Unit(x[train],f[train],first[train])
    random=Unit(x[train],f[train],first[train],np.linalg.qr(g.normal(size=(8,3)))[0])
    h=obvious(x,f);j=random(x,f)
    local=np.stack([h[test],j[test]],1)
    shuffled=np.r_[g.permutation(2048),2048+g.permutation(2048)]
    L=tensor(x,z,f,h);assert L.shape==(n,261)
    periods=[]
    for size in [128,1024]:
        tr=slice(2048,2048+size)
        def unit(action):return Unit(z[tr],action[tr],y[tr])
        relay=unit(h)
        def flat(v):return v[test]@fit(v[tr],y[tr])
        p=np.stack([relay(z[test],h[test]),flat(bind(z,h)),relay(z[test],h[test][shuffled]),unit(j)(z[test],j[test]),unit(f)(z[test],f[test]),flat(L),flat(bind(b,actual))],1)
        loss=((p-y[test,None])**2).sum(2)
        score=loss.reshape(2,2048,7).mean(1)
        gates=[];examples=[]
        for i,r in enumerate(score):
            gates.append([r[0]<=1.25*r[1]+.002,r[0]<=.025,*list(r[0]<=.5*r[2:6])])
            s=i*2048
            for k in (s,s+loss[s:s+2048,0].argmax(),s+(loss[s:s+2048,5]-loss[s:s+2048,0]).argmax()):
                t=k+3072
                examples.append(dict(t=t,x=x[t],z=z[t],force=f[t],known=[actual[t],b[t]],local=local[k],meter=first[t],swap=h[test][shuffled[k]],truth=y[t],pred=p[k],loss=loss[k]))
        periods.append(dict(size=size,score=score,gates=gates,examples=examples,wide=bool(all(r[1]<=.025 and np.all(r[1]<=.5*r[2:6]) for r in score))))
    return dict(seed=seed,local=((local-first[test,None])**2).sum(2).reshape(2,2048,2).mean(1),periods=periods,passes=bool(np.all(periods[0]['gates'])),wide=periods[0]['wide'],later=bool(np.all(periods[1]['score'][:,0]<=.025)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35400,35420)],default=lambda x:x.tolist(),allow_nan=False))
