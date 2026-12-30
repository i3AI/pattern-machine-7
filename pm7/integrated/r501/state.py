import numpy as np
from pm7.integrated.r492.local import solve

def observe(x,times):
    bank=np.stack([solve(x[i:i+64],x[i+1:i+65]) for i in range(0,512,64)])
    forecasts=np.einsum('kij,tj->tki',bank,x[512:times[-1]+1])
    loss=np.ones(8); states=[]
    for j,p in enumerate(forecasts):
        if j>=32 and j%16==0:
            w=(loss+1e-8)**-8
            states.append(w/w.sum())
        if j+1<len(forecasts):
            loss+=(((p-x[513+j])**2).mean(1)-loss)/16
    return np.array(states),forecasts[times-512],bank

def predict(messages,targets):
    count,n,d=messages.shape
    x=np.concatenate([np.ones((count,n,1)),messages],2)
    G=np.tile(np.eye(d+1),(n,1,1))
    C=np.zeros((n,d+1,8))
    outputs=[]
    for i,v in enumerate(x):
        if i>=10:
            past=x[i-10]
            G+=past[:,:,None]*past[:,None,:]
            C+=past[:,:,None]*targets[i-10]
        W=np.linalg.solve(G,C)
        outputs.append(np.einsum('ni,nij->nj',v,W))
    return np.array(outputs)
