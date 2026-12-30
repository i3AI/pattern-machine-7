import numpy as np
from ..r481.routing import fit,ridge

def extract(q):
    ids=np.array(q['model']['ids'][1]);unique,counts=np.unique(ids,return_counts=True)
    keep=unique[np.argsort(-counts,kind='stable')[:2]]
    w=np.array(q['model']['vec'][1])[keep]
    return np.pad(w,((0,2-len(w)),(0,0)))

def prepare(x):
    # training batch with 512 origins or test branches with one origin each
    if len(x)==1:
        n=np.arange(16,528)
        return x[0,n[:,None]+np.arange(-8,1)],x[0,n[:,None]+np.arange(1,9)]
    return x[:,8:17],x[:,17:25]

def issue(a,b,y,seed,route):
    x,u=prepare(a);test,_=prepare(b)
    h=lambda z:np.column_stack([np.ones(len(z)),z[:,:-1].reshape(len(z),-1)])
    if not route:
        head=ridge(np.c_[h(x),x[:,-1]],y.reshape(len(x),-1))
        return (np.c_[h(test),test[:,-1]]@head).reshape(len(test),8,32),None,None,None
    m=fit(h(x),x[:,-1],u,seed);w=m['vec'][1]
    msg=test[:,-1]@w.T
    pred=[];off=[]
    for j in range(8):
        head=ridge(np.c_[h(x),x[:,-1]@w[j]],y[:,j])
        off.append(h(test)@head[:-1])
        pred.append(off[-1]+msg[:,j,None]*head[-1])
    return np.stack(pred,1),np.stack(off,1),m['ids'][1],msg
