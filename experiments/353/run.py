from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.response_v1 import Response,bind
from pm7.carry_v1 import Carry

def run(seed):
    g=np.random.default_rng(seed)
    axes=np.array([[0,1],[2,3],[4,5]]+[g.choice(6,2,replace=False).tolist() for _ in range(9)])
    mix=np.linalg.qr(g.normal(size=(16,16)))[0]
    def panels(pairs):
        u=g.uniform(-1,1,(1024,6))
        x=np.column_stack([u,g.normal(size=(1024,10))])@mix+g.normal(0,.04,(1024,16))
        f=g.uniform(-1,1,(1024,2))
        y=((1+.6*u[:,pairs])*f[:,None]).sum(-1)+g.normal(0,.05,(1024,len(pairs)))
        return x,f,y
    test,force,meter=panels(axes)
    devices=[]
    for pair in axes:
        x,f,y=panels(pair[None])
        r=Response(16);r.add(x,f,y[:,0]);devices.append(r)
    conditions=[]
    for width in (6,3):
        net=Carry(width)
        moment=np.zeros((16,16))
        errors=[];examples=[]
        for i,r in enumerate(devices):
            net.add(r)
            if i==0:fixed=net.frame.copy()
            v=r.directions();moment+=v@v.T
            archive=np.linalg.eigh(moment)[1][:,::-1][:,:width]
            frames=[net.frame,net.frame,archive,fixed,np.eye(16)]
            W=[np.column_stack([w.ravel() for w in ws]) for ws in [net.moved,net.aligned]]
            W.extend(np.column_stack([old.solve(a) for old in devices[:i+1]]) for a in frames[2:])
            P=np.stack([bind(test@a,force)@w for a,w in zip(frames,W)],1)
            assert np.allclose(P[:,0,i],P[:,1,i])
            loss=(P-meter[:,None,:i+1])**2
            errors.append(loss.mean(0))
            if i in [0,2,5,11]:
                for skill in sorted(set([0,i])):
                    for t in [0,loss[:,0,skill].argmax()]:
                        examples.append(dict(step=i,skill=skill,t=t,x=test[t],force=force[t],codes=[test[t]@a for a in frames],pred=P[t,:,skill],truth=meter[t,skill],loss=loss[t,:,skill]))
        first=errors[-1][:,:3].mean(1)
        allskills=errors[-1].mean(1)
        initial=np.mean([errors[i][:,i] for i in range(3)],0)
        gates=[]
        for j in [0,1]:
            gates.append([first[j]<=1.25*first[2]+.002,allskills[j]<=1.25*allskills[2]+.002,first[j]<=1.25*first[4]+.002,allskills[j]<=1.25*allskills[4]+.002,first[j]<=1.25*initial[j]+.002,allskills[j]<=.5*allskills[3]])
        conditions.append(dict(width=width,errors=errors,examples=examples,first=first,initial=initial,total=allskills,gates=gates))
    a=conditions[0]
    return dict(seed=seed,axes=axes,conditions=conditions,passes=bool(all(a['gates'][0])),align=bool(all(a['gates'][1])),wins=bool(a['first'][0]<=.9*a['first'][1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35300,35320)],default=lambda x:x.tolist(),allow_nan=False))
