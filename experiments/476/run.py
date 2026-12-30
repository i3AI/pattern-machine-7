from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s475',here.parent/'475/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r476.partial import Partial
load=prev.load
names=['Joint','Output','Measured','Frozen','Local','Full']
def world(seed):
    rng=np.random.default_rng([seed,475])
    draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    D=draw();w=draw();dur=np.r_[52,rng.integers(36,69,20)]
    a=[rng.normal(size=8)]
    for n,m in zip(dur,[np.eye(8)]+[D]*8+[draw() for _ in range(4)]+[D]*8):
        w=w@m
        for _ in range(n):a.append(np.sqrt(.96)*a[-1]@w+.2*rng.normal(size=8))
    d=rng.integers(3,7,len(a));d[1+sum(dur[:9]):1+sum(dur[:13])]=rng.integers(7,12,sum(dur[9:13]));d[-1]=14
    levels=np.repeat(a,d,axis=0);s=levels+.2*rng.normal(size=levels.shape)
    rng=np.random.default_rng([seed,476]);target=levels+.2*rng.normal(size=s.shape)
    mask=np.ones_like(s,dtype=bool)
    for i in range(0,len(s),9):mask[i:i+9,rng.choice(8,2,replace=False)]=False
    return s,mask,target,d,dur

def learn(ch,x,I):
    model=Partial(ch);p=[];seen=[];flags=[];ids=set(I)
    for i,u in enumerate(x):
        model.step(u)
        if model.n==1:flags.append(i)
        if i in ids:p.append(model.forecast());seen.append(model.k>0)
    return np.array(p),np.array(seen),flags,[m.m.maps() for m in model.models[:2]]

def run(r,v,z,a):
    ch=prev.prev.prefix(r,v,z)
    s,mask,y,d,dur=world(z['seed']);I=np.array(a['I'])
    assert np.array_equal(s,a['signal'])
    pred,seen,flags,banks=learn(ch,np.where(mask,s,np.nan),I)
    full=prev.Group(ch,['Live']);f=[];ids=set(I)
    for i,x in enumerate(s):
        full.step(x,None)
        if i in ids:f.append(np.vstack([full.forecast()[:,0],full.avg]))
    assert np.allclose(np.array(f)[:,:4],np.array(a['pred'])[:,:,0])
    pred=np.concatenate([pred,np.array(f)[:,:,None]],axis=2)
    future=np.column_stack([a['future'],I])
    loss=(pred-y[future][:,:,None])**2
    starts=1+np.cumsum(dur[:-1]);ix=np.repeat(np.arange(len(d)),d)[I]
    j=np.searchsorted(starts,ix,side='right')-1;pos=ix-starts[j]+1
    early=(pos>=2)&(pos<=8)
    masks=[early&(j>=4)&(j<8),early&(j>=8)&(j<12),early&(j>=12)]
    m=np.stack([loss[k].mean((0,3)) for k in [*masks,masks[0]|masks[2],pos==1]]+[loss.mean((0,3))])
    strips=[]
    for region in [pos==1,pos>=9]:
        for keep in [seen,~seen]:
            select=region[:,None]&keep
            strips.append([int(select.sum()),loss.transpose(0,3,1,2)[select].mean(0)])
    level=np.array([[prev.prev.prev.prev.probe(bank,np.array(q['u']),np.array(q['v']))[2].mean() for q in z['probes']] for bank in banks])
    old=np.array(z['level'])[:,2]
    pooled=m[3,:3].mean(0)
    def tests(k):
        return [*[m[i,3,k]<=.85*m[i,3,3:5].min() for i in [0,2]],pooled[k]<=.95*min(pooled[3:5]),*(m[5,:3,k]<=1.05*m[5,:3,4]+.005),m[1,3,k]<=1.2*m[1,3,4]+.01,*(level[min(k,1)]<=1.2*old+.01)]
    checks=[tests(k) for k in range(3)]
    return dict(seed=z['seed'],input=np.where(mask,s,0),mask=mask,seen=seen,flags=flags,I=I,pred=pred,target=y[future],means=m,strips=strips,banks=banks,level=level,old=old,tests=checks,passed=list(map(all,checks)),extra=pooled[0]<=.9*min(pooled[1:3]),output=pooled[1]<=.9*pooled[2])
if __name__=='__main__':
    data=[run(*t) for t in zip(*map(load,[463,465,470,475]))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
