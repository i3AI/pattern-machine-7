from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s471',here.parent/'471/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r475.joint import Group
load=prev.load
names=['Live','Frozen','Local','Fixed','Told','Hold']
H=np.array([2,6,11])
def world(seed):
    rng=np.random.default_rng([seed,475])
    draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    D=draw();w=draw();dur=np.r_[52,rng.integers(36,69,20)]
    a=[rng.normal(size=8)]
    for n,m in zip(dur,[np.eye(8)]+[D]*8+[draw() for _ in range(4)]+[D]*8):
        w=w@m
        for _ in range(n):a.append(np.sqrt(.96)*a[-1]@w+.2*rng.normal(size=8))
    d=rng.integers(3,7,len(a));d[1+sum(dur[:9]):1+sum(dur[:13])]=rng.integers(7,12,sum(dur[9:13]));d[-1]=14
    return np.repeat(a,d,axis=0)+.2*rng.normal(size=(sum(d),8)),d,dur

def run(r,v,z):
    ch=prev.prefix(r,v,z);s,d,dur=world(z['seed'])
    a,b,c=[Group(ch,g) for g in [names[:3],['Fixed'],['Told']]]
    ix=np.repeat(np.arange(len(d)),d)
    starts=1+np.cumsum(dur[:-1]);I=[];pred=[];flags=[]
    for i,x in enumerate(s):
        a.step(x,None);b.step(x,i%6==0);c.step(x,i==0 or ix[i]!=ix[i-1])
        if a.n==1:flags.append(i)
        if i%5 or ix[i]<starts[0] or ix[i]==len(d)-1:continue
        I.append(i);pred.append(np.concatenate([a.forecast(),b.forecast(),c.forecast(),np.tile(a.avg,(4,1,1))],axis=1))
    I=np.array(I);idx=ix[I];j=np.searchsorted(starts,idx,side='right')-1;pos=idx-starts[j]+1
    future=np.column_stack([I[:,None]+H,np.cumsum(d)[idx]])
    loss=((np.array(pred)-s[future][:,:,None])**2).mean(3)
    early=(pos>=2)&(pos<=8)
    masks=[early&(j>=4)&(j<8),early&(j>=8)&(j<12),early&(j>=12)]
    m=np.stack([loss[k].mean(0) for k in [*masks,masks[0]|masks[2],pos==1]]+[loss.mean(0)])
    banks=[g.models[0].m.maps() for g in [a,c]]
    level=np.array([[prev.prev.prev.probe(bank,np.array(q['u']),np.array(q['v']))[2].mean() for q in z['probes']] for bank in banks])
    old=np.array(z['level'])[:,2]
    def tests(k,l):
        return [*[m[i,3,k]<=.8*m[i,3,1:3].min() for i in [0,2]],m[3,:3,k].mean()<=.95*m[3,:3,[1,2,3,5]].mean(1).min(),*(m[5,:3,k]<=1.05*m[5,:3,2]+.005),m[1,3,k]<=1.20*m[1,3,2]+.01,*(level[l]<=1.2*old+.01)]
    checks=[tests(0,0),tests(4,1)]
    return dict(seed=z['seed'],signal=s,d=d,dur=dur,I=I,future=future,flags=flags,pred=pred,means=m,banks=banks,level=level,old=old,tests=checks,live=all(checks[0]),told=all(checks[1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(*z) for z in zip(*map(load,[463,465,470]))],default=lambda x:x.tolist(),allow_nan=False))
