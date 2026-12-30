"""Controller over candidate commands with learned response models."""
import numpy as np
from .conditional_v1 import Reader

angles=np.arange(8)*np.pi/4
A=np.vstack([[0.,0.],np.column_stack([np.cos(angles),np.sin(angles)])])
plans=np.repeat(np.array([[a,b] for a in A for b in A]),4,axis=1)
hs=[1,4,8]
cost=.01*(plans**2).sum(2).mean(1)

def update(models,y,a,t):
    for h,m in models.items():
        i=np.arange(1+m.n,t-h+1)
        assert i[-1]+h==t
        m.update(np.column_stack([y[i-1],y[i],np.ones(len(i)),a[i[:,None]+np.arange(h)].reshape(len(i),-1)]),y[i+h])

def forecast(models,mode,history):
    initial=np.tile(np.r_[history.ravel(),1.],(81,1))
    if mode=='Roll':
        states=[]
        for j in range(8):
            q=models[1].predict(np.column_stack([initial,plans[:,j]]))
            initial[:,:2]=initial[:,2:4]
            initial[:,2:4]=q
            if j+1 in hs:states.append(q)
    else:
        states=[m.predict(np.column_stack([initial,plans[:,:h].reshape(81,-1)])) for h,m in models.items()]
    return np.stack(states,1)

def exact(x,v):
    out=[]
    for j in range(8):
        v=.82*v-.07*x+.1*plans[:,j]
        x=x+v
        if j+1 in hs:out.append(x)
    return np.stack(out,1)

def utility(p,goal):
    energy=cost if p.shape[1]==3 else .01*(plans[:,0]**2).sum(1)
    return ((p-goal)**2).sum(2).mean(1)+energy
