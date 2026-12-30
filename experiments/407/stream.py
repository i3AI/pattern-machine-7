from banks import *
from pm7.relation_v1 import relation,average
here=Path(__file__).resolve().parent

from pm7.history_v1 import taps,products

def data(seed,timing):
    rng=np.random.default_rng([seed,407])
    frames,_,dial,cmd,_=world(seed);n=len(cmd)
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(n)<.003,-1,1))
    d=dial[np.maximum(0,np.arange(n)-np.where(sign>0,16,112))] if timing else sign*dial
    x,y=probes(rng,d)
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    P,H=encode(x,y,8);M,G=encode(u,v,1)
    def sensors(q):
        h,k=divmod(q,64)
        def bank(C,D,L,n):
            m,p,f=L[h]
            return dict(x=C[:,q*n],y=D[:,q*n],local=f[k,:,0],z=m[k],upper=p[k])
        return [bank(x,y,H,8),bank(u,v,G,1)]
    return rng,cmd,sign,d,dial,P,M,sensors

