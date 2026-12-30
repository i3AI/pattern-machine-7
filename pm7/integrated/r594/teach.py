import numpy as np
from pm7.integrated.r589.stack import unit,emit,fit
def patches(x):
    q=np.arange(-1,3)
    return np.stack([np.roll(x,(-i,-j),axis=(-2,-1))[...,::2,::2] for i in q for j in q if i in [0,1] or j in [0,1]],-1)
def surround(a):
    return np.stack([np.roll(a,(-i,-j),axis=(-2,-1)) for i in range(-1,2) for j in range(-1,2)],-1)
def predict(x,y,b,R,order):
    z=surround(b).reshape(len(x),196,9)
    wrong=surround(np.roll(b,5,axis=2)).reshape(len(x),196,9)
    W=fit(z[:128].reshape(-1,9),y[:128].reshape(-1,4))
    truth=z@W
    mem=[(np.empty((0,2,12)),np.empty((0,9 if i==4 else 4))) for i in range(6)]
    for t in range(0,len(x),8):
        if t>=128:
            test=x[t:t+8].reshape(-1,2,12);out=[]
            for i,(a,c) in enumerate(mem):
                u=emit(test,unit(a,c,R))[0]
                out.append((u@W if i==4 else u).reshape(8,196,4))
            out=np.stack(out,1).clip(-.5,.5)
        for s in range(t,t+8):
            ids=order[s];mask=ids[:8]
            if t>=128:
                ok=np.mean((truth[s,mask]-y[s,mask])**2)<np.mean((out[s-t,0,mask]-y[s,mask])**2)
                yield s,out[s-t],ok,truth[s],W
            else:ok=True
            for i,(a,c) in enumerate(mem):
                take=mask if t>=128 and ((i==0 and not ok) or i==2) else ids
                if i==4:target=z[s]
                elif t<128 or i in [2,5]:target=y[s]
                else:
                    target=(wrong[s]@W if i==3 else truth[s].copy());target[mask]=y[s,mask]
                mem[i]=(np.concatenate([a,x[s,take]])[-8192:],np.concatenate([c,target[take]])[-8192:])
