import numpy as np
from pm7.integrated.r589.stack import unit,emit
def windows(a,t):
    return np.stack([a[t[:,None]+np.arange(i,i+4)].mean(1) for i in (-7,-3)],1)
def forecast(x,R):
    n=len(x)
    a=np.c_[x,np.ones(n)];pair=np.stack([np.roll(a,1,axis=0),a],1)
    fast=np.zeros_like(a);fast[:,-1]=1
    slow=np.zeros((n+8,2,11))
    for t in range(512,n,512):
        fast[t:t+512,:11]=emit(pair[t:t+512],unit(pair[1:t],x[2:t+1],R[0]))[0]
        if t>=2048:
            prev=np.arange(519,t-8)
            for j,b in enumerate([fast,a]):
                m=unit(windows(b,prev),x[prev+9],R[1])
                slow[t+8:t+520,j]=emit(windows(b,np.arange(t,t+512)),m)[0]
    return fast[:,:11],slow[:n]
def decide(x,R,t):
    fast,s=forecast(x,R)
    h=np.stack([s[:,0],np.roll(s[:,0],32,axis=0),s[:,1]],1)
    f=fast[t,None]
    u=t[:,None]-np.arange(16,0,-1)
    d=h[u]-fast[u,:,None].transpose(0,1,3,2)
    residual=x[u+1,None,:]-fast[u,None,:]
    w=((d*residual).sum((1,3))/((d*d).sum((1,3))+1e-9)).clip(0,1)
    z=f+(h[t]-f)*w[:,:,None]
    return np.stack([z[:,0],f[:,0],h[t,0],(f[:,0]+h[t,0])/2,z[:,1],z[:,2],x[t]],1),w,h[t]
