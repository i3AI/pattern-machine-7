import numpy as np
from pm7.integrated.r546.unit import Unit,watch
def group(y):
    return y.reshape(2,14,2,14).transpose(0,2,1,3).reshape(4,196)
def field(y):
    return y.reshape(-1,2,2,14,14).transpose(0,1,3,2,4).reshape(-1,28,28)
def record(y):
    return dict(watch(y,set(),range(len(y)),[]))
def predict(y,outputs,h,freeze=None):
    u=Unit(np.array([[[.5],[0.]],[[.5],[0.]],[[.5],[0.]]]))
    errors=[];motion=[];tickets={}
    for t,frame in enumerate(y):
        if t:motion.append((group(frame-y[t-1])**2).mean(1))
        if t>=h:
            j=t-h
            b=group(y[j])
            a=group(outputs[j][h//2])
            target=group(frame)
            errors.append(np.stack([((target-z)**2).mean(1) for z in (a,b)]))
            if freeze is None or t<freeze:
                X,P,O=tickets.pop(j)
                if j%4==0:batch=[]
                batch.append((X,P,O,np.broadcast_to((target-b).reshape(1,-1,1),P.shape)))
                if j%4==3:
                    x,p,o,z=[np.concatenate(v,1) for v in zip(*batch)]
                    u.observe((x,p,o),z)
        errors=errors[-4:]
        motion=motion[-4:]
        if t%4==0:
            E,C=np.mean(errors[-4:],0) if errors else np.zeros((2,4))
            D=np.mean(motion[-4:],0) if motion else np.zeros(4)
            features=np.stack([(C-E)/(C+E+1e-8),np.zeros(4),(D-.001)/(D+.001)])
            features=np.stack([np.ones_like(features),features],2)
            g,n,f=(features@u.w)[...,0].clip(0,1)
            gains=np.stack([g,g[::-1],C/(C+E+1e-8),np.full(4,.5),np.ones(4),np.zeros(4),n,f])
        b=group(frame)
        delta=group(outputs[t][h//2])-b
        if freeze is None or t<freeze:
            x=(features[:,:,None]*delta[None,:,:,None]).reshape(3,-1,2)
            tickets[t]=u.issue(x,np.zeros((3,784,1)))
        yield t,field(b+gains[:,:,None]*delta),gains,np.stack([E,C,D]),u.w.copy()

