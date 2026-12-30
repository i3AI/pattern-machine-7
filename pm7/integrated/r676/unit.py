import numpy as np

def norm(w):
    return w/np.maximum(np.linalg.norm(w,axis=0),1e-12)
def step(w,g):
    w+=g*min(.04,.2/max(np.linalg.norm(g),1e-12))
class Unit:
    def __init__(self,S,R,i,fixed):
        self.i=i;self.S=S.copy();self.R=R.copy()
        if i>=5:
            self.S=None if i==5 else fixed
            self.R=np.zeros((len(S) if i==5 else fixed.shape[1],8))
    def issue(self,x,sign):
        if self.i==4:x=np.tile(x.reshape(len(x),3,-1).sum(1)/np.sqrt(3),(1,3))
        z=x if self.S is None else x@self.S
        y=z@self.R
        alt=(z+.1*sign)@self.R if self.i in (0,2,4) else None
        return x,z,y,alt
    def learn(self,v,y,mask,sign,perm):
        x,z,p,alt=v
        e=(y-p)*mask
        if self.i in (0,1,2,4):
            if self.i==1:credit=e@self.R.T
            else:
                gain=.5*(e**2-((y-alt)*mask)**2).sum(1)
                if self.i==2:gain=gain[perm]
                credit=gain[:,None]*sign*10
            step(self.S,x.T@credit/len(x))
            self.S=norm(self.S)
        step(self.R,z.T@e/len(x))

def build(k,w):
    r=np.random.default_rng([676,k,w,1])
    S=norm(r.normal(size=(3*w,4))/np.sqrt(3*w))
    R=r.normal(size=(4,8))/2;R[:,2:]=0
    fixed=np.linalg.qr(r.normal(size=(3*w,min(3*w,(S.size+R.size)//8))))[0]
    return [Unit(S,R,i,fixed) for i in range(7)]
