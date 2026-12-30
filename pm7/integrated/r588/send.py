import numpy as np
from pm7.integrated.r587.credit import lift,fit,top
from pm7.integrated.r560.project import solve
def models(x,y,R,G):
    modes=[[],[],[]]
    for j in range(2):
        a=x[:,j];msg=x[:,1-j]@R[1-j]
        gram=a.T@a
        for i,b in enumerate([msg,np.ones((len(x),1)),np.vstack([np.zeros((1,8)),msg[:-1]])]):
            target=(b[:,:,None]*y[:,None,:]).reshape(len(x),-1)
            W=solve(gram,a.T@target)
            modes[i].append(top(W@W.T))
    D=x.shape[-1]
    Ps=[np.array(m) for m in modes]+[np.array([np.eye(D)[:,:4]]*2),G]
    if D==12:
        W=fit(lift(x),y);T=W[24:].reshape(12,12,4)
        Ps.append(np.array([top(A@A.T+B@B.T) for A,B in [(W[:12],T.reshape(12,48)),(W[12:24],T.transpose(1,0,2).reshape(12,48))]]))
    for P in Ps:
        z=np.einsum('bjd,jdf->bjf',x[-512:],P)
        yield P,fit(lift(z),y[-512:])
