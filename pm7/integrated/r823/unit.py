from pm7.integrated.r822.unit import *
import copy
class Lasting(Population):
    def __init__(self):
        super().__init__()
        self.ids=[];self.peak=np.zeros(0);self.total=np.zeros(0)
        self.track=True;self.logs=[]
    def recruit(self,X,Y,s,x,y):
        b=dict(X=X,Y=Y,s=s,x=x,y=y,h=np.zeros(16),loss=np.zeros(2),basis=None)
        self.admit(Actor([b]),len(self.ids))
    def admit(self,model,index,drop=None):
        if drop is not None:
            self.ids.pop(drop);self.models.pop(drop)
            self.h=np.delete(self.h,drop,1);self.score=np.delete(self.score,drop,2);self.n=np.delete(self.n,drop,1)
            self.peak=np.delete(self.peak,drop);self.total=np.delete(self.total,drop)
        self.ids.append(index);self.models.append(model)
        self.peak=np.r_[self.peak,0.];self.total=np.r_[self.total,0.]
        self.h=np.pad(self.h,((0,0),(0,1),(0,0),(0,0)))
        self.score=np.pad(self.score,((0,0),(0,0),(0,1),(0,0)),constant_values=.25)
        self.n=np.pad(self.n,((0,0),(0,1),(0,0)),constant_values=1)
        self.a,self.d,self.scale,self.A,self.D,self.W=[np.stack([getattr(u,key) for u in self.models]) for key in ('a','d','scale','A','D','W')]
    def finish(self):
        self.peak=np.maximum(self.peak,self.total/512)
        self.logs.append(np.stack([np.array(self.ids),self.total/512,self.peak]))
        self.total.fill(0)
    def choose(self,X,Y,s,x,y,t,q):
        m=((halves(X,Y).mean(1)-self.a[:,:4])*self.d[:,:4]).sum(2)/self.scale[:,:4]
        self.v=np.einsum('ni,nij->nj',m,self.A)
        self.u=self.D.reshape(-1,4,4)*m[:,:,None];self.h*=.9
        f=np.concatenate([X.ravel(),Y.ravel()])
        def direct(j,z):return (f@self.W[:,j,:128])[:,None,:]+z@self.W[:,j,128:]
        O,d=self.predict(s,x)
        if self.track and len(self.ids)>1:
            c=self.score[0,s]/self.n[s]
            w=np.exp(-(c-c.min())/.05);w/=w.sum()
            terms=w[:,0,None,None]*O[0]+w[:,1,None,None]*direct(s,x)
            pred=terms.sum(0)
            excl=(pred-terms)/np.maximum(1-w.sum(1)[:,None,None],1e-12)
            self.total+=np.square(excl-y).mean((1,2))-np.square(pred-y).mean()
        err=y-O
        loss=np.empty((*err.shape[:2],2))
        loss[:,:,0]=(err*err).mean((2,3));loss[:,:,1]=((y-direct(s,x))**2).mean((1,2))
        self.score[:,s]=.85*self.score[:,s]+loss
        self.n[s]=.85*self.n[s]+1
        self.update(s,d[None],err)
        cost=self.score[:,t]/self.n[t]
        cost[1]=(self.score[1]/self.n).mean(0)
        cost[3]=0;cost[4,:-1]=np.inf
        w=np.exp(-(cost-cost.min((1,2),keepdims=True))/.05)
        winner=cost[2].argmin();w[2]=0;w[2].flat[winner]=1
        w/=w.sum((1,2),keepdims=True)
        self.O,self.delta=self.predict(t,q)
        self.t=t
        out=(w[:,:,0,None,None]*self.O+w[:,:,1,None,None]*direct(t,q)).sum(1)
        return out,w,loss

