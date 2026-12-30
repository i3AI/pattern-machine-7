import numpy as np
from pm7.integrated.r529.scale import unit,local,patches
def cancellation(y,keys,signs):
    total=np.zeros((2,8,28,28));count=np.zeros((2,8))
    expected=np.zeros_like(y);snap=[]
    for t in range(0,len(y),4):
        if t and t%192==0:snap.append(total/np.maximum(count[:,:,None,None],1))
        b=keys[t//4];a=signs[t//4]
        for i,h in enumerate([1,3]):
            expected[t+h]=a*total[i,b]/max(count[i,b],1)
            total[i,b]+=a*(y[t+h]-y[t])
            count[i,b]+=1
    return expected,snap
def stream(x,k,fresh=False):
    step=192 if fresh else len(x)
    pred=[];banks=[]
    for start in range(0,len(x),step):
        for i,(v,c,B) in enumerate(unit(x[start:start+step],1,1,k,0)):
            pred.append(v)
            if i%192==191:banks.append(B.copy())
    return np.array(pred),banks
def probe(y,B):
    indices=np.arange(192).reshape(8,24)[:,1:-1].flatten()
    p=patches(y)
    return np.stack([local(p[i-1],y[i],p[i],B)[0] for i in indices])

