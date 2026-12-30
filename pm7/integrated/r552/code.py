import numpy as np
from pm7.integrated.r546.unit import Unit

def local(y,m):
    u=[Unit(np.zeros((1,32,16))) for _ in range(3)]
    last=np.zeros(16);pending={};xs=[];fs=[]
    for t,frame in enumerate(y):
        x=np.stack([last,frame if m[t] else last])
        f=[]
        for h,unit in zip((1,3,5),u):
            old=pending.pop((t,h),None)
            if old is not None and m[t]:unit.observe(old,frame[None,None])
            ticket=unit.issue(x.reshape(1,1,32),np.zeros((1,1,16)))
            if t and m[t] and m[t-1]:pending[t+h,h]=ticket
            f.append(ticket[2][0,0])
        last=x[1]
        xs.append(x);fs.append(f)
    return np.array(xs),np.array(fs)
def features(x,f,state,valid):
    blocks=[f.reshape(len(x),48)/np.sqrt(3),f[:,0],x.reshape(len(x),32)/np.sqrt(2),state/np.sqrt(2)]
    basis=[np.linalg.svd(a[:256][valid[:256]],full_matrices=False)[2][:8] for a in blocks]
    # Three sources have only six independent privileged coordinates.
    traj,single,hist,priv=[a@b.T for a,b in zip(blocks,basis)]
    priv=np.pad(priv,((0,0),(0,8-priv.shape[1])))
    simple=x.reshape(len(x),8,4).mean(2)
    raw=x[:,1].reshape(len(x),8,2).mean(2)
    lag=np.zeros_like(traj);lag[7:]=traj[:-7]
    z=np.stack([traj,single,hist,simple,raw,priv,lag],1)
    return z,basis
def read(z,ok,y,m,h):
    # No reader target later than t can influence the forecast issued at t.
    unit=Unit(np.zeros((6,8,16)))
    lag=Unit(np.zeros((1,8,16)))
    pending={};pred=[]
    for t,data in enumerate(z):
        for i,u in enumerate((unit,lag)):
            old=pending.pop((t,i),None)
            if old is not None and m[t]:u.observe(old,np.broadcast_to(y[t],old[2].shape))
        a=unit.issue(data[:6,None],np.zeros((6,1,16)))
        b=lag.issue(data[6:,None],np.zeros((1,1,16)))
        if ok[t]:pending[t+h,0]=a
        if t>=7 and ok[t-7]:pending[t+h,1]=b
        pred.append(np.vstack([a[2][:,0],b[2][:,0]]))
    return np.array(pred)

