import numpy as np
from pm7.integrated.r588.send import lift,fit,top
def project(x,P):
    return np.stack([x[:,j]@P[j] for j in range(2)],1)
def unit(x,y,R,mode='send'):
    axes=[]
    for j in (0,1):
        if mode in ('plain','wide'):
            axes.append(np.eye(12)[:,:4 if mode=='plain' else 12]);continue
        msg=x[:,1-j]@R[1-j]
        if mode=='shift':msg=np.vstack([np.zeros((1,8)),msg[:-1]])
        W=fit(x[:,j],(msg[:,:,None]*y[:,None,:]).reshape(len(x),-1))
        axes.append(top(W@W.T))
    P=np.stack(axes)
    return P,fit(lift(project(x[-512:],P)),y[-512:])
def emit(x,m):
    q=project(x,m[0])
    return lift(q)@m[1],q
def forecast(x,Y,R,T):
    z=np.zeros((T,2,12))
    for t in range(1024,T,512):
        end=t-5
        for j in (0,1):
            b=x[:,2*j:2*j+2]
            m=unit(b[:end],Y[:end,j],R[j])
            z[t:t+512,j]=emit(b[t:t+512],m)[0]
    return z
