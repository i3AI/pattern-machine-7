import numpy as np
from ..r444.memory import design
from ..r446.inference import revise

def project(s):
    u,_,v=np.linalg.svd(s)
    return .9*u@v

class Loop:
    def __init__(self,w,a,b):
        self.w=np.stack(w)
        self.history=[(a,b) for _ in range(3)]

    def step(self,x,y,full):
        xx=x.T@x;xy=x.T@y
        local=np.linalg.solve(xx+2*np.eye(8),xy)
        outputs=[local];trace=[]
        for a,b in [*self.history,full]:
            maps=(self.w@design(a,b).T).reshape(-1,8,8)
            p=revise(maps,np.ones(len(maps))/len(maps),x,y)
            center=np.einsum('i,ijk->jk',p,maps)
            estimate=np.linalg.solve(xx+24*np.eye(8),xy+24*center)
            outputs.append(estimate)
            trace.append(dict(a=a,b=b,p=p,center=center))
        up=np.stack([local,outputs[2],project(outputs[3])])
        self.history=[(b,m) for (_,b),m in zip(self.history,up)]
        return np.stack([*outputs,np.zeros((8,8))]),up,trace
