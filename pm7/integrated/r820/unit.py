from pm7.integrated.r816.unit import *
class Population:
    def __init__(self):
        self.models=[]
        self.h=np.zeros((5,0,4,4))
        self.score=np.zeros((5,4,0,2));self.n=np.zeros((4,0,1))
    def recruit(self,X,Y,s,x,y):
        assert len(X)==1024
        b=dict(X=X,Y=Y,s=s,x=x,y=y,h=np.zeros(16),loss=np.zeros(2),basis=None)
        self.models=(self.models+[Actor([b])])[-16:]
        self.h=np.pad(self.h,((0,0),(0,1),(0,0),(0,0)))[:,-16:]
        self.score=np.pad(self.score,((0,0),(0,0),(0,1),(0,0)),constant_values=.25)[:,:,-16:]
        self.n=np.pad(self.n,((0,0),(0,1),(0,0)),constant_values=1)[:,-16:]
        self.a,self.d,self.scale,self.A,self.D,self.W=[np.stack([getattr(u,key) for u in self.models]) for key in ('a','d','scale','A','D','W')]
    def predict(self,j,x):
        a=x@self.a[:,4+j].reshape(-1,4,4)
        d=x@self.d[:,4+j].reshape(-1,4,4)*self.scale[:,4+j,None,None]
        v=self.v[:,j]+(self.h[:,:,:,j]*self.u[:,:,j]).sum(2)
        return a+d*v[:,:,None,None],d
    def update(self,j,d,err):
        u=self.u[:,:,j]
        self.h[:,:,:,j]+=u*((err*d).sum((2,3))/(1+(d*d).sum((2,3))*(u*u).sum(1)))[:,:,None]
    def choose(self,X,Y,s,x,y,t,q):
        m=((halves(X,Y).mean(1)-self.a[:,:4])*self.d[:,:4]).sum(2)/self.scale[:,:4]
        self.v=np.einsum('ni,nij->nj',m,self.A)
        self.u=self.D.reshape(-1,4,4)*m[:,:,None];self.h*=.9
        f=np.concatenate([X.ravel(),Y.ravel()])
        def direct(j,z):return (f@self.W[:,j,:128])[:,None,:]+z@self.W[:,j,128:]
        O,d=self.predict(s,x)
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
    def observe(self,pick,y):
        i=np.arange(5)[:,None];j=np.arange(len(self.models))
        d=self.delta[j,pick[:,None]][:,:,None,:]
        err=(y[:,None]-self.O[i,j,pick[:,None]])[:,:,None,:]
        self.update(self.t,d,err)
