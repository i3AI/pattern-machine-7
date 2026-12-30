import numpy as np
from pm7.integrated.r546.unit import Unit
def weight(loss,energy):
    a=np.exp(-6*(loss-loss.min())/(energy+.01))
    return a/a.sum()
def path(y,m,j):
    u=Unit(np.zeros((1,8,16)))
    copies=np.empty((0,8,16))
    history=[];errors=np.empty((1,0));ids=[]
    ticket=None
    for t in range(1,len(y)):
        if ticket is not None and m[t,j]:
            target=y[t,j]
            obs=((forecasts-target)**2).mean(1)
            errors=np.column_stack([errors,obs])[:,-5:]
            history=(history+[(ticket[0][0,0],target)])[-5:]
            u.observe(ticket,target[None,None])
        if (t+1)%32==0:
            copies=np.concatenate([u.w,copies[:39]])
            ids=([t]+ids)[:40]
            errors=np.insert(errors,1,np.nan,axis=0)[:41]
        ticket=None
        if not (m[t-1,1-j] and m[t,1-j]):continue
        x=y[t-1:t+1,1-j].reshape(8,4).mean(1)
        ticket=u.issue(x[None,None],np.zeros((1,1,16)))
        maps=np.concatenate([u.w,copies])
        forecasts=x@maps
        if len(history)<5:continue
        X,Y=map(np.stack,zip(*history))
        energy=(Y**2).mean()
        valid=np.isfinite(errors).all(1)
        w=np.zeros(len(maps));w[valid]=weight(errors[valid].mean(1),energy)
        retro=weight(((X@maps-Y)**2).mean((1,2)),energy)
        outputs=np.stack([w@forecasts,forecasts[0],forecasts[valid].mean(0),retro@forecasts,np.zeros(16)])
        yield t,outputs,w,retro,valid,ids,x

