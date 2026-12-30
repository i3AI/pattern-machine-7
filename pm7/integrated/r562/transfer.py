import numpy as np
from pm7.integrated.r557.link import Link
def record(x,y):
    u=Link(x.shape[1],y.shape[1])
    recent=[]
    for i,(a,b) in enumerate(zip(x,y)):
        if i==7*len(x)//8:
            entry=u.maps()[1:3]
            err=((x[i:i+8]@entry-y[i:i+8])**2).mean((1,2))
        if i>=len(x)-8:recent.append((a@u.maps()[1:3]-b)**2)
        u.observe(a,b)
    def ratio(z):return (z[0]-z[1])/(z.sum()+1e-8)
    return u.maps()[1:3],np.array([1.,ratio(np.mean(recent,(0,2))),ratio(err)])
def apply(links,beta,constant):
    f=np.stack([v[1] for v in links]);a=(.5+f@beta).clip(0,1)
    w=np.column_stack([a,np.ones(2),np.zeros(2),np.full(2,.5),.5-.5*f[:,1],np.full(2,constant),a[::-1]])
    matrices=[p[1]+w[i,:,None,None]*(p[0]-p[1]) for i,(p,_) in enumerate(links)]
    return matrices,f,w

