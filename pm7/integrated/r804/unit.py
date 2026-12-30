from pm7.integrated.r802.unit import *
class Context:
    def __init__(self,n):
        self.C=np.zeros((n+1,n+1))
    def observe(self,v):
        a=np.r_[v,1.]
        self.C+=np.outer(a,a)
    def groups(self):
        C=self.C/self.C[-1,-1]
        live=abs(C[:-1,-1])<.8
        return (C[:-1,:-1]>.5)&live[:,None]&live[None,:]&~np.eye(len(live),dtype=bool)
    def predict(self,v,visible,oracle):
        G=self.groups()
        j=np.r_[visible,len(v)]
        reg=np.r_[v[visible],1]@np.linalg.solve(self.C[np.ix_(j,j)]+np.eye(len(j)),self.C[j,:-1])
        out=np.stack([G@v,v,np.full(len(v),v.sum()),np.roll(G,(1,1),(0,1))@v,reg,oracle@v])
        out[:,visible]=v[visible]
        return out>0
def signs(u,keys,x,y):
    def mse(T):
        d=(((u.frame.x@T)[:,:,None,:2]-u.frame.z)**2).sum(3)
        src=np.where(d.min(2)<=u.frame.radius2,d.argmin(2),64)
        xx=np.pad(x,((0,0),(0,0),(0,1)),constant_values=np.nan)
        diff=(np.take_along_axis(xx,src[:,None,:],2)-y)**2
        return np.nansum(diff,(1,2))/np.maximum(1,np.isfinite(diff).sum((1,2)))
    T=u.frame.T[keys]
    return np.sign(mse(T)-mse(np.linalg.inv(T)))
def condition(u,keys,on):
    b=copy.deepcopy(u)
    b.frame.T[keys[on]]=np.linalg.inv(u.frame.T[keys[on]])
    return b
