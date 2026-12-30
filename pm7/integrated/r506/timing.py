import numpy as np
N=16384
def regress(messages,targets):
    # One solve per batch of eight predictions. At batch start t the answer
    # for origin t-h is available for a target ending h transitions ahead.
    x=np.concatenate([np.ones((*messages.shape[:2],1)),messages],2)
    nf=x.shape[1];B=N//8
    xb=x.reshape(B,8,nf,9).transpose(0,2,1,3)
    g=np.cumsum(xb.swapaxes(2,3)@xb,0)+np.eye(9)
    out=[]
    for j,h in enumerate([8,40]):
        # At t=8b, rows 0..t-h inclusive. Add one row to the complete batches.
        i=np.arange(0,N,8)-h
        valid=i>=0
        a=i[valid]
        y=targets[:,j]
        c=np.cumsum(xb.swapaxes(2,3)@y.reshape(B,1,8,8),0)
        G=np.concatenate([np.tile(np.eye(9),(1,nf,1,1)),g])[a//8]
        C=np.concatenate([np.zeros((1,nf,9,8)),c])[a//8]
        G+=x[a,:,:,None]*x[a,:,None,:]
        C+=x[a,:,:,None]*y[a,None,None,:]
        W=np.zeros((B,nf,9,8));W[valid]=np.linalg.solve(G,C)
        out.append(W)
    return np.stack(out,2)

def schedules(m,d,weights,visits,random):
    held=np.zeros((4,8));level=np.full(4,np.log(.1));left=np.full(4,1024)
    oracle=np.zeros(N,bool);oracle[visits[visits+7<N]+7]=True
    sends=np.zeros((N,8),bool)
    scores=np.zeros((N,4));thresholds=np.zeros_like(scores)
    previous=np.vstack([np.zeros(8),m[:-1]])
    scores[:,2]=((d[:N]-previous)**2).mean(1)
    scores[:,3]=oracle
    for t in range(N):
        delta=(m[t]-held[0])@weights[t//8,0,:,1:,:]
        scores[t,0]=(delta*delta).mean()
        scores[t,1]=((m[t]-held[1])**2).mean()
        thresholds[t]=np.exp(level)
        send=scores[t]>thresholds[t]
        send[3]|=random[t] and not oracle[t]
        send=(send|(left==N-t))&(left>0)
        sends[t,:4]=send
        held[send]=m[t]
        level=np.clip(level+.12*(send-left/(N-t)),np.log(1e-7),np.log(10.))
        left-=send
    sends[::16,4]=True;sends[:,5]=random;sends[:,6]=True;sends[:,7]=sends[::-1,0].copy()
    return sends,scores,thresholds

def apply(m,sends,y):
    times=np.maximum.accumulate(np.where(sends,np.arange(N)[:,None]+1,0),axis=0)
    held=np.vstack([np.zeros(8),m])[times]
    W=regress(held,y)
    forecasts=np.einsum('btmi,bmhij->btmhj',held.reshape(-1,8,8,8),W[:,:,:,1:,:])+W[:,None,:,:,0,:]
    return held,forecasts.reshape(N,8,2,8)
