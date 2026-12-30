import numpy as np
from pm7.integrated.r581.expect import fit,basis,with_bias
def route(x):
    # Cyclic future queue. A block issues up to 43 ticks ahead.
    queue=np.zeros((64,12,140));history=[];prev=None
    for t in range(64,len(x),32):
        b=x[max(0,t-512):t]
        L=fit(with_bias(b[:,:56]),b[:,56:])
        P=basis(L[:-1])
        if prev is not None:
            u,_,v=np.linalg.svd(P.T@prev);P=P@u@v
        prev=P
        local=(with_bias(x[t:t+32,:56])@L).clip(0,1)
        z=b[:,56:]@P
        codes=with_bias(x[t-1:t+31,56:]@P)
        for j in range(12):
            S=fit(with_bias(z[:-1-j]),b[j+1:,56:])
            queue[(np.arange(t,t+32)+j)%64,j]=(codes@S).clip(0,1)
        if t<96:continue
        losses=np.mean(history,0) if history else np.zeros(12)
        index=losses.argmin()
        bank=queue[np.arange(t,t+32)%64]
        yield t,local,bank,index,queue[np.arange(t-1,t+31)%64,index],losses
        history=(history+[np.mean((bank-x[t:t+32,None,56:])**2,(0,2))])[-6:]
