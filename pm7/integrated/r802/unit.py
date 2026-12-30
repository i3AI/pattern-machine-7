from pm7.integrated.r800.unit import *
import copy
class Repair:
    def __init__(self,u):
        self.base=u;K=np.flatnonzero(~u.gate)
        T=u.frame.T[K]
        self.keys=K
        self.T=np.concatenate([T,(T[:,None]@T[None,:]).reshape(-1,3,3)])
        y=(u.frame.x@self.T)[:,:,:2]
        d=((y[:,:,None]-u.frame.z)**2).sum(3)
        self.M=np.where(d.min(2)<=u.frame.radius2,d.argmin(2),-1)
        self.s=np.zeros((13,len(self.T)))
        self.local=Learner();self.global_model=Learner()
    def update(self,a,X,Y):
        self.s*=.5
        for key in range(13):
            x=X[a==key];y=Y[a==key]
            # Total savings per possible origin and measured outcome.
            ix=np.isfinite(x).astype(float);iy=np.isfinite(y).astype(float)
            x0=np.nan_to_num(x);y0=np.nan_to_num(y)
            R=ix.T@(np.nan_to_num(y-self.base.mu)**2-y0*y0)+2*x0.T@y0-(x0*x0).T@iy
            self.s[key]+=np.where(self.M>=0,R[self.M,np.arange(64)],0).sum(1)
        self.local.stats*=.5;self.local.add(a,X,Y)
        self.global_model.update(a,X,Y)
    def pick(self,mode):
        u=copy.deepcopy(self.base)
        if mode=='Frozen':return u
        if mode=='Global':return self.global_model
        if mode=='Relearn':
            n,x,y,xx,yy,xy=self.local.stats.transpose(1,0,2,3)
            N=np.maximum(1,n)
            rho=np.where(n>=4,(xy-x*y/N)/np.sqrt(np.maximum((xx-x*x/N)*(yy-y*y/N),1e-12)),0)
            M=np.where(rho.max(1)>.65,rho.argmax(1),u.m)
            u.frame.T[self.keys]=Frame(u.frame.z,M).T[self.keys]
        else:
            score=np.roll(self.s,1,0) if mode=='Shift' else self.s.copy()
            score[self.keys,np.arange(len(self.keys))]+=2
            if mode=='Single':score=score[:,:len(self.keys)]
            u.frame.T[self.keys]=self.T[score[self.keys].argmax(1)]
        return u
def brightness(u,x,p,q,opt):
    ix=np.arange(len(x));M=u.maps(p)[ix,:,q];A=inspect(M,opt,'Request')
    V=x[ix[:,None],A]
    return np.column_stack([M,A,V,answer(M,A,V,u.mu[q])])
