import json,importlib.util
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'038/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def key(c):
    return np.unique(c['code'],axis=0,return_inverse=True)[1]
def run(seed):
    t=m.run(seed)
    r=np.random.default_rng(seed+8000)
    raw=np.arange(16)
    fine=key(t['first'])
    def estimate(groups):
        history=groups[order]
        same=history[:,:,None]==history[:,None,:]
        prior=same & (raw[None,:]<np.minimum(raw[:,None],8))
        yes=(prior & (y[:,None,:]==1)).any(2)
        no=(prior & (y[:,None,:]==0)).any(2)
        prob=.5+.5*yes-.5*no
        likelihood=np.where(y,prob,1-prob)
        likelihood[:,8:]=1
        likelihood[yes&no & (raw<8)]=0
        return prob,np.column_stack([np.ones(len(y)),likelihood[:,:-1].cumprod(1)])
    def blend(*args):
        q,w=map(np.stack,zip(*args))
        den=w.sum(0)
        return np.divide((q*w).sum(0),den,out=np.full_like(den,.5),where=den>0)
    out=dict(seed=seed,source=t,tasks=[])
    for n in [4,8,16]:
        order=r.random((256,16)).argsort(1)
        labels=r.integers(2,size=(256,n))
        y=np.take_along_axis(labels,order%n,axis=1)
        a,b,c=[estimate(g) for g in [key(t['models']['repeat'][1]),fine,raw]]
        q=dict(two=a[0],one=b[0],symbol=c[0],equal=(a[0]+b[0]+c[0])/3,adaptive=blend(a,b,c),
               noTwo=blend(b,c),noRaw=blend(a,b),oracle=estimate(raw%n)[0])
        for name,g in [('compose',t['compose']),('direct',t['models']['all'][1])]:
            q[name]=blend(estimate(key(g)),b,c)
        assert np.all(q['symbol']==.5)
        w=np.stack([a[1],b[1],c[1]],2)[:,8,:]
        scores={}
        for name,v in q.items():
            d=np.abs(v-y)
            scores[name]=dict(error=(d[:,8:]**2).mean(),early=(d[:,:8]**2).mean(),
                              acc=((d[:,8:]<.5)+.5*(d[:,8:]==.5)).mean(),demo=v[:4,8:].tolist())
        out['tasks'].append(dict(n=n,order=order[:4].tolist(),labels=y[:4].tolist(),scores=scores,
                                 weights=(w/w.sum(1,keepdims=True))[:4].tolist()))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(740,760)]))
