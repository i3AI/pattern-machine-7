import json,sys,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.competition_v1 import Online,Competition

def run(seed):
    g=np.random.default_rng(seed)
    order=g.permutation(3)
    mix=np.stack([np.linalg.qr(g.normal(size=(8,8)))[0] for _ in range(4)])
    sources=[Online() for _ in range(3)]
    bank=Competition(3)
    mean,direct=Online(2),Online(2)
    log=[];examples=[]
    def observe(n,high):
        signs=np.ones((4,n,1))
        if not high:
            signs=g.choice([-1,1],size=(4,n,1))
            signs[:3,signs[3,:,0]>0]=-1
            assert not np.any((signs[3]>0)&(signs[:3]>0))
        u=signs*g.uniform(.2,1,(4,n,2))
        x=np.concatenate([u,g.normal(size=(4,n,6))],2)@mix+g.normal(0,.025,(4,n,8))
        f=g.uniform(-1,1,(n,2))
        k=1+.6*u
        y=k[:3]*f
        distant=(y[true]@np.array([[1,1],[-1,1]])/np.sqrt(2))*k[3]+g.normal(0,.03,(n,2))
        local=y+g.normal(0,.03,y.shape)
        actions=np.stack([s.predict(x[j],f) for j,s in enumerate(sources)])
        candidates=np.stack([unit.predict(x[3],a) for unit,a in zip(bank.candidates,actions)],1)
        p=np.stack([candidates[:,chosen],candidates[:,true],candidates[:,order[0]],mean.predict(x[3],actions.mean(0)),direct.predict(x[3],f)],1)
        loss=((p-distant[:,None])**2).sum(2)
        return x,f,local,distant,actions,candidates,p,loss
    for t in range(48):
        true=int(order[int(16<=t<32)])
        chosen=bank.choose()
        train=observe(128,False)
        X,F,L,D,A,C,P,E=observe(256,True)
        if t in (15,16,19,31,32,35,47):
            for i in [0,E[:,0].argmax()]:
                examples.append(dict(t=t,x=X[:,i],force=F[i],local=L[:,i],actions=A[:,i],candidates=C[i],pred=P[i],truth=D[i],loss=E[i]))
        x,f,local,distant,actions,candidates,p,loss=train
        log.append(dict(true=true,chosen=chosen,practice=loss.mean(0),test=E.mean(0),errors=((candidates-distant[:,None])**2).sum((0,2))))
        # All outcomes now available. Only practice rows enter the updates.
        bank.learn(x[3],actions,distant,candidates)
        mean.learn(x[3],actions.mean(0),distant)
        direct.learn(x[3],f,distant)
        for j,s in enumerate(sources):s.learn(x[j],f,local[j])
        assert bank.candidates[0].rows[0].n==min(2,t+1)*128
    ok=np.array([a['true']==a['chosen'] for a in log])
    stable=np.array([np.mean([a['test'] for a in log[t:t+8]],0) for t in [8,24,40]])
    count=np.array([ok[t:t+8].sum() for t in [8,24,40]])
    delay=[next((i for i in range(15) if ok[t+i:t+i+2].all()),16) for t in [16,32]]
    r,k,f,m,d=stable.T
    gates=[np.all(count>=7),np.all(r<=1.25*k+.002),np.all(r<=.5*m),np.all(r<=.5*d),r[1]<=.5*f[1],max(delay)<=4]
    return dict(seed=seed,log=log,examples=examples,stable=stable,count=count,delay=delay,gates=gates,passes=bool(all(gates)),quick=bool(gates[-1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35500,35520)],default=lambda x:x.tolist(),allow_nan=False))
