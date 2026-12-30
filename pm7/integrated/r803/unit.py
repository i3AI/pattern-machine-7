from pm7.integrated.r802.unit import *
class Discover(Repair):
    def __init__(self,u):
        super().__init__(u)
        self.n=np.zeros((13,64,64));self.bad=self.n.copy()
        self.fit={m:u.frame.T.copy() for m in ['Free','Rigid','Direct']}
        self.prev=u.frame.T.copy()
    def update(self,a,X,Y):
        super().update(a,X,Y)
        self.n*=.8;self.bad*=.8
        f=self.base.frame
        for k in self.keys:
            x=X[a==k];y=Y[a==k]
            self.n[k]+=np.isfinite(x).astype(float).T@np.isfinite(y)
            self.bad[k]+=(np.abs(x[:,:,None]-y[:,None,:])>.35).sum(0)
            ok=(self.n[k]>=5)&(self.bad[k]==0)
            idx=np.flatnonzero(ok.sum(0)==1)
            H=f.x[idx];Z=f.z[ok[:,idx].argmax(0)]
            t=f.T[k]
            def score(T):
                D=(((f.x@T)[:,None,:2]-f.z)**2).sum(2)
                e=np.flatnonzero(D.min(1)<=f.radius2)
                v=x[:,D[e].argmin(1)]
                return np.nansum(np.where(np.isfinite(v),(y[:,e]-self.base.mu[e])**2-(y[:,e]-v)**2,0))
            default=score(t)
            for m in ('Free','Rigid'):
                old=self.fit['Direct'][k] if m=='Free' else self.prev[k]
                self.fit[m][k]=old if score(old)>default+2 else t
            F=t.copy();R=t.copy()
            if len(idx)>=6 and np.linalg.matrix_rank(H)==3:
                F[:,:2]=np.linalg.lstsq(H,Z,rcond=None)[0]
                U,_,V=np.linalg.svd((H[:,:2]-H[:,:2].mean(0)).T@(Z-Z.mean(0)))
                R[:2,:2]=U@V;R[2,:2]=Z.mean(0)-H[:,:2].mean(0)@R[:2,:2]
            self.fit['Direct'][k]=F;self.prev[k]=R
    def pick(self,mode):
        if mode not in self.fit:return super().pick(mode)
        u=copy.deepcopy(self.base);u.frame.T[:]=self.fit[mode];return u
