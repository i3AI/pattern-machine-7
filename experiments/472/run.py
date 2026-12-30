from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s471',here.parent/'471/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r472.bridge import Bridge,transport,receiver
load=prev.load
names=['Learned','Exact','Shift','Naive','Local','Direct','Prior']

def source(r,v,z,t):
    ch=prev.prefix(r,v,z)
    m=prev.EventLoop(prev.EventStore(ch,'Once'),'Once');d=prev.Direct(ch)
    a,dur,D,_=prev.world(t['seed']);cut=sum(dur[:13])
    for x,y,h in zip(a[:cut],a[1:cut+1],t['conditions'][0]['pred']):
        for k,model in [(0,m),(3,d)]:
            assert np.array_equal(model.predict(x),h[k])
            model.observe(x,y)
    return m.maps(),d.maps(),np.stack(ch.stored()),D

def world(seed,D):
    rng=np.random.default_rng([seed,472]);draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    Q=draw()
    def motion(w,n):
        a=[rng.normal(size=8)]
        for _ in range(n):a.append(np.sqrt(.96)*a[-1]@w+.2*rng.normal(size=8))
        return np.stack(a)
    shared=motion(draw(),23)
    u=shared+.1*rng.normal(size=shared.shape);v=shared@Q+.1*rng.normal(size=shared.shape)
    paths=[]
    for _ in range(12):
        w=draw();prefix=motion(w,64)
        pair=[];noise=.2*rng.normal(size=(16,8))
        for g in [D,draw()]:
            a=list(prefix)
            for e in noise:a.append(np.sqrt(.96)*a[-1]@w@g+e)
            pair.append(np.stack(a)@Q)
        paths.append(pair)
    return Q,u,v,np.array(paths)

def run(r,v,z,t):
    W,H,A,D=source(r,v,z,t)
    Q,u,b,s=world(t['seed'],D)
    p=Bridge(8);h=Bridge(8)
    for x,y,f in zip(u,b,np.roll(b,12,axis=0)):p.observe(x,y);h.observe(x,f)
    P=p.coordinates();F=h.coordinates()
    banks=[transport(W,P),transport(W,Q),transport(W,F),W,np.empty((0,8,8)),transport(H,P),transport(A,P)]
    pred=np.array([[[receiver(signal,bank,k==5) for k,bank in enumerate(banks)] for signal in pair] for pair in s])
    err=((pred-s[:,:,None,1:])**2).mean((0,4))
    means=np.stack([err[:,:,64],err[:,:,65:72].mean(2),err[:,:,72:].mean(2),err.mean(2)],axis=1)
    def tests(k):
        return [*(means[0,1,k]<=.75*means[0,1,2:]),means[1,1,k]<=1.2*means[1,1,4]+.01,means[:,3,k].mean()<=1.05*means[:,3,4].mean()+.005]
    return dict(seed=t['seed'],Q=Q,P=P,F=F,u=u,v=b,signal=s,banks=banks,pred=pred,means=means,tests=tests(0),passed=all(tests(0)),opportunity=all(tests(1)))
if __name__=='__main__':
    data=[run(*t) for t in zip(*map(load,[463,465,470,471]))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
