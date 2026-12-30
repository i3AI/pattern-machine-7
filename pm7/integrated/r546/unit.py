import numpy as np
from pm7.integrated.r524.spatial import patches

class Unit:
    def __init__(self,w):
        self.w=w.copy()
        self.eye=np.eye(w.shape[1])
        self.g=np.broadcast_to(self.eye,(*w.shape[:2],w.shape[1])).copy()
        self.h=1.1*w
        self.error=self.prior_error=0.
    def issue(self,x,p):
        return x,p,p+x@self.w
    def observe(self,ticket,y):
        x,p,out=ticket
        self.error=.9*self.error+.1*((out-y)**2).mean(1)
        self.prior_error=.9*self.prior_error+.1*((p-y)**2).mean(1)
        self.g=.9*self.g+x.swapaxes(-2,-1)@x
        self.h=.9*self.h+x.swapaxes(-2,-1)@(y-p)
        self.w=np.linalg.solve(self.g+.1*self.eye,self.h)

def control(initial,effects,bg,goals,random,explore,changes):
    u=Unit(np.stack([initial,0*initial]))
    keys=np.r_[np.eye(8),-np.eye(8)]
    state=prev=np.zeros((2,784))
    for t,q in enumerate(goals):
        base=.8*prev[:,None]
        options=u.issue(keys,base)[2]
        a=np.argmin((options@q-.04)**2,axis=1)
        ticket=u.issue(keys[a,None],base)
        state=.8*state+changes[t]*(keys[a]@effects)
        display=bg[t,1]+state
        yield t,a,state,prev,ticket[2][:,0],display
        prev=display-bg[t,0]
        u.observe(ticket,prev[:,None])

def tile(v):
    return v.reshape(4,7,4,7,-1).transpose(0,2,1,3,4).reshape(16,49,-1)
def image(v):
    return v.reshape(4,4,7,7).transpose(0,2,1,3).reshape(28,28)
def inputs_at(y,old):
    p=tile(y)
    return np.concatenate([tile(patches(y[None]))-p,p-tile(old)],axis=-1),p
def watch(stream,checkpoints,origins,snaps):
    units=[Unit(np.zeros((16,10,1))) for _ in (1,3)]
    pending=[{},{}]
    old=None
    for t,y in enumerate(stream):
        x,p=inputs_at(y,y if old is None else old)
        old=y
        for h,u,queue in zip((1,3),units,pending):
            if t>=h:u.observe(queue.pop(t),p)
            queue[t+h]=u.issue(x,p)
        if t+1 in checkpoints:snaps.append(np.stack([u.w for u in units]))
        if t in origins:
            yield t,np.stack([image(q[t+h][2]) for q,h in zip(pending,(1,3))]).clip(0,1)

