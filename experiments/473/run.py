from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s470',here.parent/'470/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r473.clock import Clock,Flat
load=prev.prev.prev.load
names=['Inferred','Fixed','Tick','Hold','Local','Flat','Told']
def world(seed):
    rng=np.random.default_rng([seed,473])
    C=np.linalg.qr(np.random.default_rng([seed,470]).normal(size=(8,8)))[0]
    A=prev.prev.prev.world(seed)[-1][48]/.94
    levels=[rng.normal(size=8)]
    for w in [C]*24+[A]*24+[-A]*24+[C]*23:
        levels.append(.94*levels[-1]@w+np.sqrt(.19)*rng.normal(size=8))
    d=np.r_[rng.integers(3,10,95),10]
    s=np.repeat(levels,d,axis=0)+.2*rng.normal(size=(sum(d),8))
    return s,d

def run(z):
    s,d=world(z['seed']);bank=np.array(z['banks'][2])
    a,b,c,t=[Clock(bank) for _ in range(4)];f=Flat()
    ix=np.repeat(np.arange(len(d)),d);ends=np.cumsum(d)
    pred=[];flags=[]
    for i,x in enumerate(s):
        p=a.step(x,local=True)
        pred.append([p,b.step(x,i%6==0),c.step(x,True),a.avg.copy(),a.avg@a.local,f.step(x),t.step(x,i==0 or ix[i]!=ix[i-1])])
        flags.append(a.n==1)
    I=np.flatnonzero((ix>=4)&(ix<95))
    y=np.stack([s[I+6],s[ends[ix[I]]]])
    loss=((np.array(pred)[I]-y[:,:,None])**2).mean(3)
    m=loss.mean(1)
    def tests(j):return [*(m[:,j,None]<=.85*m[:,1:4]).ravel(),*(m[:,j,None]<=.9*m[:,4:6]).ravel()]
    truth=np.r_[True,np.diff(ix)>0]
    return dict(seed=z['seed'],signal=s,dur=d,pred=pred,flags=flags,means=m,tests=tests(0),clock=all(tests(0)[:6]),passed=all(tests(0)),toldclock=all(tests(6)[:6]),told=all(tests(6)),extra=sum(flags&~truth),miss=sum(~np.array(flags)&truth))
if __name__=='__main__':
    data=[run(z) for z in load(470)]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
