from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s476',here.parent/'476/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r477.evidence import Reader
load=prev.load
names=['Both','Lower','Upper','Frozen','Local','Known','Joint']
def matrices(seed,dur):
    rng=np.random.default_rng([seed,475]);draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    D=draw();w=draw()
    intervals=rng.integers(36,69,20)
    assert np.array_equal(dur[1:],intervals)
    rng.normal(size=8)  # initial level precedes the four unrelated draws
    out=[w]
    for n,m in zip(dur,[np.eye(8)]+[D]*8+[draw() for _ in range(4)]+[D]*8):
        w=w@m;out.extend([w]*n)
    return np.sqrt(.96)*np.array(out)

def learn(ch,x,I,truth,ix):
    m=Reader(ch,names[:5]);p=[];flags=[];ids=set(I)
    for i,u in enumerate(x):
        if m.n:before=(m.k,m.avg)
        m.step(u)
        if m.n==1:
            flags.append(i)
            if i:m.old=np.where(before[0],before[1],0 if m.old is None else m.old@truth[ix[i-1]])
        if i in ids:p.append(m.forecast(truth[ix[i]]))
    return np.array(p),flags,[a.maps() for a in m.models[:3]]

def summarize(loss,ix,dur,seen,level,old):
    starts=1+np.cumsum(dur[:-1])
    j=np.searchsorted(starts,ix,side='right')-1;pos=ix-starts[j]+1
    early=(pos>=2)&(pos<=8)
    masks=[early&(j>=4)&(j<8),early&(j>=8)&(j<12),early&(j>=12)]
    m=np.stack([loss[k].mean((0,3)) for k in [*masks,masks[0]|masks[2],pos==1]]+[loss.mean((0,3))])
    strips=np.stack([loss.transpose(0,3,1,2)[region[:,None]&keep].mean(0) for region in [pos==1,pos>=9] for keep in [seen,~seen]])
    pooled=m[3,:3].mean(0)
    def gain(k):return [*[m[i,3,k]<=.85*m[i,3,3:5].min() for i in [0,2]],pooled[k]<=.95*min(pooled[3:5])]
    def tests(k):return [*gain(k),*(m[5,:3,k]<=1.05*m[5,:3,4]+.005),m[1,3,k]<=1.2*m[1,3,4]+.01,*(level[k]<=1.2*old+.01)]
    checks=[tests(k) for k in range(3)]
    samples=np.concatenate([np.flatnonzero(j==k)[:6] for k in range(20)])
    return samples,dict(means=m,strips=strips,tests=checks,passed=list(map(all,checks)),extra=pooled[0]<=.95*pooled[[1,2,6]],known=all(gain(5)))

def run(r,v,z,a):
    ch=prev.prev.prev.prefix(r,v,z)
    s,mask,y,d,dur=prev.world(z['seed']);I=np.array(a['I']);ix=np.repeat(np.arange(len(d)),d)
    x=np.where(mask,s,np.nan);truth=matrices(z['seed'],dur)
    pred,flags,banks=learn(ch,x,I,truth,ix)
    assert flags==a['flags']
    pred=np.concatenate([pred,np.array(a['pred'])[:,:,[0]]],axis=2)
    level=np.array([[prev.prev.prev.prev.prev.probe(bank,np.array(q['u']),np.array(q['v']))[2].mean() for q in z['probes']] for bank in banks])
    target=np.array(a['target'])
    loss=(pred-target[:,:,None])**2
    samples,summary=summarize(loss,ix[I],dur,np.array(a['seen']),level,np.array(a['old']))
    return dict(seed=z['seed'],sample=samples,I=I[samples],input=np.where(mask,s,0)[I[samples]],mask=mask[I[samples]],seen=np.array(a['seen'])[samples],flags=flags,pred=pred[samples],target=target[samples],banks=banks,level=level,old=a['old'],**summary)
if __name__=='__main__':
    data=[run(*t) for t in zip(*map(load,[463,465,470,476]))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
