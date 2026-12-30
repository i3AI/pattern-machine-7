from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s473',here.parent/'473/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r474.time import Translator,Delayed
load=prev.load
names=['Count','Blend','Flat','One','Fixed','Mode','Hold','Future']
H=np.array([2,6,11])
def world(seed):
    rng=np.random.default_rng([seed,474]);C=np.linalg.qr(np.random.default_rng([seed,470]).normal(size=(8,8)))[0]
    A=prev.prev.prev.prev.world(seed)[-1][48]/.94
    levels=[rng.normal(size=8)]
    for w in [C]*36+[A]*36+[-A]*36+[C]*36:
        levels.append(.94*levels[-1]@w+np.sqrt(.19)*rng.normal(size=8))
    d=np.r_[rng.integers(3,7,48),rng.integers(7,12,48),rng.integers(3,7,48),14]
    return np.repeat(levels,d,axis=0)+.2*rng.normal(size=(sum(d),8)),d

def run(z):
    s,d=world(z['seed']);ix=np.repeat(np.arange(len(d)),d)
    T=Translator(z['banks'][2]);heads=[Delayed(2),Delayed(6)]
    pred=[];prob=[];I=[]
    for i,x in enumerate(s):
        out,p=T.step(x);pair=[m.step(x,out) for m in heads]
        if not 8<=ix[i]<144:continue
        I.append(i);prob.append(p[H])
        pred.append([[p[h]@out,*pair[min(j,1)],out[1],out[round(h/6)],out[p[h].argmax()],out[0],out[ix[i+h]-ix[i]]] for j,h in enumerate(H)])
    I=np.array(I);pred=np.array(pred)
    err=((pred-s[I[:,None]+H][:,:,None])**2).mean(3)
    m=err.mean(0);pooled=m[:2].mean(0)
    masks=[(ix[I]>=k)&(ix[I]<k+8) for k in [48,96]]
    early=np.stack([err[k,:2].mean((0,1)) for k in [*masks,masks[0]|masks[1]]])
    def gates(k):return [pooled[k]<=.9*min(pooled[3:7]),pooled[k]<=1.05*pooled[2]+.005,early[2,k]<=1.2*early[2,2]+.01]
    event=((pred[:,0,3]-s[np.cumsum(d)[ix[I]]])**2).mean()
    return dict(seed=z['seed'],signal=s,dur=d,I=I,pred=pred,prob=prob,means=m,early=early,event=event,tests=[gates(0),gates(1)],count=all(gates(0)),blend=all(gates(1)),long=m[2,0]<=.9*min(m[2,3:7]),extra=pooled[0]<=.95*pooled[1],future=gates(7)[0])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(z) for z in load(470)],default=lambda x:x.tolist(),allow_nan=False))
