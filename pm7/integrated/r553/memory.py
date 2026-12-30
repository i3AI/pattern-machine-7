import numpy as np
from pm7.integrated.r546.unit import Unit

def query(x):
    return x.reshape(2,8,4).mean(2)
def combine(bank,history):
    X,Y=map(np.stack,zip(*history))
    loss=(((X.transpose(1,0,2)[None]@bank)-Y.transpose(1,0,2)[None])**2).mean((2,3))
    scale=(Y**2).mean((0,2))+.01
    w=np.exp(-6*(loss-loss.min(0))/scale)
    w/=w.sum(0)
    return np.stack([(w[:,:,None,None]*bank).sum(0),bank[0],bank.mean(0),(w[:,:,None,None]*bank[::-1]).sum(0)]),w
def memory(y):
    u=Unit(np.zeros((2,8,16)));bank=[];history=[]
    for t in range(1,len(y)):
        if t>=2:
            u.observe(ticket,y[t,:,None])
            history=(history+[(ticket[0][:,0],y[t])])[-5:]
        if (t+1)%32==0:bank=([u.w.copy()]+bank)[:40]
        x=query(y[t-1:t+1].transpose(1,0,2))[::-1]
        ticket=u.issue(x[:,None],np.zeros((2,1,16)))
        if history:
            yield t,combine(np.stack([u.w]+bank),history)

