import numpy as np
from pm7.integrated.r849.unit import regression
def history(x):
    s=np.concatenate([np.zeros_like(x[:1]),x.cumsum(0)])
    return (s[:-1]-s[np.maximum(0,np.arange(len(x))-8)])/8
def predict(q,y):
    p=np.zeros(len(q))
    for i in range(128,len(q),128):
        a=max(8,i-1024)
        u=q[a:i];b=y[a:i]
        if len(u)<u.shape[1]:
            w=u.T@np.linalg.solve(u@u.T+.01*len(u)*np.eye(len(u)),b)
        else:
            w=np.linalg.solve(u.T@u+.01*len(u)*np.eye(u.shape[1]),u.T@b)
        p[i:i+128]=q[i:i+128]@w
    return p
def learn(z,maps,bank,context):
    a=(z[:,:4]@(maps[1]-maps[0]).T)*z[:,1:]
    early=a[:,:2].mean(1);late=a[:,2:].mean(1);e=a.mean(1)
    err=np.stack([((early@w.T-late)**2).mean(1) for w in bank],1)
    y=err[:,0]-err[:,1]
    i,j=np.triu_indices(e.shape[1],1)
    choice=np.stack([predict(history(e[:,i]*e[:,j]),y),predict(history(e),y),history(y)],1)
    msg=np.stack([e@w.T for w in bank],1)
    rolling=np.zeros_like(e)
    for i in range(384,len(e),32):
        w=regression(early[i-384:i],late[i-384:i])
        rolling[i:i+32]=e[i:i+32]@w.T
    s=e[:,None]+np.concatenate([msg[np.arange(len(e))[:,None],(choice>0).astype(int)],rolling[:,None],msg.mean(1,keepdims=True),msg[np.arange(len(e)),context][:,None],np.zeros_like(msg)],1)
    idx=maps.argmax(2)[(s>0).astype(int),np.arange(e.shape[1])]
    gain=maps.max(2)[(s>0).astype(int),np.arange(e.shape[1])]
    gain[:,-1]=0
    p=np.repeat(z[:,-1,None],8,1);out=[]
    for j in range(3):
        p=np.take_along_axis(p,idx,2)*gain
        if j!=1:out.append(.5+.5*p)
    return dict(P=np.stack(out,1),s=s,e=e,err=err,choice=choice,msg=msg)

