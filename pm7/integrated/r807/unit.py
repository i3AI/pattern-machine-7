from pm7.integrated.r806.unit import *

class Bridge:
    def __init__(self,u,r):
        self.low=u;self.high=Unit(1,r)
        self.basis=np.stack([u.basis(j) for j in range(2)])
        self.mean=[];self.std=[]
        for j,g in enumerate(u.stats):
            a,b,C,D=g.centered()
            self.mean.append(a.reshape(4,16))
            P=(np.eye(4)[:,:,None]*self.basis[j]).reshape(4,64)
            self.std.append(np.sqrt(np.diag(P@C@P.T)))
        self.mean=np.stack(self.mean);self.std=np.stack(self.std)
        self.history=[]
    def message(self,j,x,y):
        return ((encode(x,y)-self.mean[j])*self.basis[j]).sum(-1)/self.std[j]
    def observe(self,x,y):
        self.history.append(np.stack([self.message(j,x[j,0],y[j,0]) for j in range(2)]))
        self.history=self.history[-40:]
        self.low.observe(x,y)
    def update(self):
        a,b=np.stack(self.history[-8:]).transpose(1,0,2)
        self.high.observe(a.reshape(1,2,1,4,4),b.reshape(1,2,1,4,4))
    def forecast(self,x,y,q):
        h=np.stack(self.history)
        A,B=np.stack([h[-4:],h[-36:-32]]).transpose(2,0,1,3)
        v=self.message(0,x,y)
        z=self.high.predict(0,0,A[:,None],B[:,None],np.tile(v,(2,1,1,1)))[:,:,0,0]
        recent=v@np.linalg.solve(A[0].T@A[0]+.2*np.eye(4),A[0].T@B[0])
        m=np.stack([z[0,0],z[0,1],z[0,2],z[1,0],z[0,4],recent])
        maps=self.mean[1]+(m*self.std[1])[:,:,None]*self.basis[1]
        pred=q@maps.reshape(6,4,4,4)
        direct=self.low.predict(0,1,x[None],y[None],q[None])[0,0]
        return np.concatenate([pred,direct[None]]),v,m
