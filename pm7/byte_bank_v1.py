"""Two scales of online prediction on byte streams, no vocabulary."""
import numpy as np
from .hierarchy_v1 import Unit

def byte_bank(z,record=()):
    n=len(z)//512*512
    y=np.unpackbits(z[:n,None],axis=1).astype(float)*2-1
    x=np.vstack([np.zeros(8),y[:-1]])
    low=Unit(8,8,4);top=Unit(4,4,2)
    last=np.zeros(4);examples={};rows=[]
    for i in range(0,n,512):
        parts=[low.observe(x[j:j+64],y[j:j+64]) for j in range(i,i+512,64)]
        a,_,g,p=map(np.vstack,zip(*parts))
        m=a.reshape(64,8,4).mean(1);prior=np.vstack([last,m[:-1]])
        last=m[-1].copy()
        b,_,_,f=top.observe(prior,m)
        for t in record:
            if i<t<=i+512:
                k=(t-i)//8-1
                examples[t]=dict(before=x[t-1],forecast=p[t-i-1],bits=y[t-1],previous=prior[k],upper=f[k],message=m[k])
        rows.append(np.column_stack([m,b,g.reshape(64,8,64).mean(1)]))
    return np.vstack(rows),examples
