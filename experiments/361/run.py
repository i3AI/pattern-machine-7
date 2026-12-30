from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.anticipate_v1 import Anticipate
from pm7.phase_v1 import fit

def rot(a):
    r=np.zeros((8,8))
    for i,t in enumerate(a):
        r[2*i:2*i+2,2*i:2*i+2]=[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]
    return r

def test(seed,rho):
    g=np.random.default_rng(seed)
    mix,basis=[np.linalg.qr(g.normal(size=(8,8)))[0] for i in range(2)]
    m=rho*rot([.28,-.36,.19,-.23])
    x=g.normal(size=(97,512,8))
    for t in range(1,97):x[t]=x[t-1]@m+np.sqrt(1-rho**2)*x[t]
    meter=x+g.normal(0,.05,x.shape)
    z=x@mix
    shifts=[basis@rot(np.array([1,1,1,0])*min(t,48)*np.pi/96)@basis.T for t in range(1,65)]
    z[33:]=z[33:]@np.stack(shifts)
    z+=g.normal(0,.025,z.shape)
    n=384
    w=fit(z[:27,:n].reshape(-1,8),meter[:27,:n].reshape(-1,8))
    modes=['Live','Locked','Adjacent','Fixed','TrueMotion','Known']
    nets=[Anticipate(z[:33],n,k) for k in modes]
    if seed==36100:check=Anticipate(z[:33,:n],n,'Live')
    errors=[];examples=[]
    for t in range(33,97):
        correction=shifts[t-33].T
        prior=[net.predict(mix.T@m@mix if net.mode=='TrueMotion' else None) for net in nets]
        state=[net.observe(z[t],p,correction if net.mode=='Known' else None) for net,p in zip(nets,prior)]
        if seed==36100:
            check.observe(z[t,:n],check.predict())
            assert np.allclose(check.previous,state[0][:n])
        P,H=[np.stack(v,1)[n:] for v in [prior,state]]
        truth=meter[t,n:]
        A=P@w;B=H@w
        loss=np.stack([((A-truth[:,None])**2).mean(2),((B-truth[:,None])**2).mean(2),((P-H)**2).mean(2)],2)
        errors.append(loss.mean(0))
        if t in [48,64,80,96]:
            for j in [0,loss[:,0,1].argmax()]:
                examples.append(dict(t=t,lane=j+n,previous=z[t-1,j+n],current=z[t,j+n],truth=truth[j],prior=A[j],corrected=B[j],loss=loss[j],internal=P[j],state=H[j]))
    score=np.mean(np.array(errors).reshape(4,16,6,3),1)
    a,b,c,d,e,f=score[2:].transpose(1,0,2)
    gates=np.array([a[:,1]<=f[:,1]+.05,a[:,1]<=.25*d[:,1],a[:,1]<=.25*c[:,1],a[:,0]<=f[:,0]+.06])
    return dict(score=score,errors=errors,examples=examples,gates=gates,passes=bool(gates.all()),wins=bool(a[:,1].mean()<=.9*b[:,1].mean()))
def run(seed):
    conditions=[test(seed,r) for r in [.997,.85]]
    return dict(seed=seed,conditions=conditions,passes=conditions[0]['passes'],volatile=conditions[1]['passes'],wins=conditions[0]['wins'])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36100,36120)],default=lambda x:x.tolist(),allow_nan=False))
