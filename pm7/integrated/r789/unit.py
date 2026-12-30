import numpy as np
from pm7.integrated.r784.unit import Unit,clear

def moments(a,v):
    s=np.zeros((len(a),16));m=np.zeros_like(s)
    ix=np.arange(len(a))[:,None];s[ix,a]=v;m[ix,a]=1
    mean=s.sum(0)/np.maximum(m.sum(0),1)
    z=s-m*mean
    C=(z.T@z)/np.maximum(m.T@m,1)
    np.fill_diagonal(C,0)
    return mean,C

def match(old,new):
    m,C=old;n,D=new
    means=m.argsort()[n.argsort().argsort()]
    cost=((np.sort(D,1)[:,None]-np.sort(C,1)[None])**2).sum(2)+(n[:,None]-m)**2
    p=np.zeros(16,int)
    for _ in range(16):
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        p[i]=j;cost[i,:]=np.inf;cost[:,j]=np.inf
    def score(P):return ((m[P]-n)**2).sum(1)+((C[P[:,:,None],P[:,None,:]]-D)**2).sum((1,2))
    swaps=np.tile(np.arange(16),(121,1))
    a,b=np.triu_indices(16,1);t=np.arange(1,121)
    swaps[t,a]=b;swaps[t,b]=a
    def refine(q):
        for _ in range(32):
            i=score(q[swaps]).argmin()
            if not i:break
            q=q[swaps[i]]
        return q
    options=np.stack([refine(p),refine(means)])
    return options[score(options).argmin()],means

def process(u,q,read,t,mapper,forced=None):
    latent=mapper[q]
    A=u.act(latent,'Random' if t//64%4==0 else 'Goal')
    a=mapper.argsort()[A] if forced is None else forced
    v=read(a)
    return a,u.infer(latent,mapper[a],v)
