from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.recruit_v2 import Bank,Rule
from pm7.coordinates_v2 import update

def world(seed):
    r=np.random.default_rng(seed)
    familiar=[0,1,2,4,8]
    states=np.concatenate([r.permutation(familiar) for _ in range(3)]+[r.permutation([i for i in range(16) if i not in familiar]),r.permutation(familiar)])
    sizes=r.integers(12,21,len(states));phase=np.repeat(np.arange(len(states)),sizes)
    n=len(phase)
    mat=np.linalg.qr(r.normal(size=(8,8)))[0]@np.diag(np.linspace(.65,1.35,8))@np.linalg.qr(r.normal(size=(8,8)))[0]
    signs=2*((states[phase,None]>>np.arange(4))&1)-1
    step=.94*np.exp(.75j*signs)
    noise=r.normal(size=(n*64+1,8))
    latent=noise.view(complex).copy()
    latent[1:]*=np.sqrt(1-.94**2)
    for i,v in enumerate(np.repeat(step,64,axis=0)):latent[i+1]+=latent[i]*v
    def sensor(u):return 2*np.tanh(u.view(float)@mat/2)
    y=sensor(latent)
    ref=sensor(latent[:-1].reshape(n,64,4)*step[:,None])
    return np.concatenate([np.ones((n,64,1)),y[:-1].reshape(n,64,8)],2),y[1:].reshape(n,64,8),states,phase,mat,ref

from pm7.readout_v1 import Reader
def run(seed,previous):
    x,z,states,phase,mat,ref=world(seed)
    reader=Reader()
    start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    keep=set([start[15],start[15]+1,start[15]+2,start[21]+1,start[26]+1,len(x)-1])
    log=[];examples=[];changes=[]
    old=[np.eye(8),np.eye(8)];early=np.eye(8)
    maps=[old[0],early,old[1],np.linalg.inv(mat),np.eye(8)]
    for i,(a,b) in enumerate(zip(x,z)):
        if i>=64 and i%64==0:
            q=slice(max(0,i-256),i)
            old,warm=update(x[q],z[q],old)
            if i==64:early=old[0]
            maps=[old[0],early,old[1],np.linalg.inv(mat),np.eye(8)]
            changes.append(dict(t=i,maps=maps,warm=warm))
        pred,trace=reader.predict(a,maps)
        if i in keep:
            examples.append(dict(t=i,x=a[0],target=b[0],pred=pred[:,0],experts=reader.bank.pred[:,0].copy(),prior=reader.bank.alpha,trace=trace,version=len(changes)-1))
        reader.learn(a,b)
        log.append([phase[i],states[phase[i]],*((pred-b)**2).mean((1,2))])
    l=np.array(log);off=np.arange(len(l))-start[phase]
    assert np.array_equal(l[:,7:9],np.array(previous['log'])[:,6:8])
    def score(mask):
        return np.stack([l[mask&sel,2:].mean(0) for sel in [off==0,(off>0)&(off<3),off>=3,off>=0]])
    s=score((phase>=15)&(phase<26));t=score(phase>=26);e=s[1];a=t[2]
    checks=np.column_stack([e<=.9*min(e[4],e[5]),e<=.95*e[6],e<=1.25*e[3]+.01,a<=1.25*a[3]+.01,s[3]<=.95*s[3,5]])
    gates=checks.all(1);orig=np.array(previous['score'])[1,:4]
    return dict(seed=seed,changes=changes,log=l,examples=examples,score=s,ret=t,checks=checks,gates=gates,old=orig,beats=e[:4]<=.8*orig,passes=bool(gates[0]),early=bool(gates[1]),viable=bool(e[3]<=min(.8*e[5],.95*e[6])))
if __name__=='__main__':
    prior=json.loads((here.parent/'432/results.json').read_text())
    (here/'results.json').write_text(json.dumps([run(row['seed'],row) for row in prior],default=lambda x:x.tolist(),allow_nan=False))
