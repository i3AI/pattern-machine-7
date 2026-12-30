"""Online forecasts with a choice of independent or jointly fitted sources."""
import numpy as np

class Map:
    def __init__(self,d,discount=.8):
        self.discount=discount
        self.xx=np.zeros((d,d));self.xy=np.zeros((d,2));self.n=0
        self.w=self.xy.copy()
    def update(self,x,y):
        self.xx=self.discount*self.xx+x.T@x
        self.xy=self.discount*self.xy+x.T@y
        self.n=self.discount*self.n+len(x)
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)

class Router:
    def __init__(self,k):
        self.maps=[Map(2) for _ in range(k)]
        self.errors=np.zeros(k)
        self.joint=Map(2*k)
    def predict(self,x):
        p=np.stack([x[:,j]@m.w for j,m in enumerate(self.maps)],axis=1)
        return p,self.errors.argmin(),x.reshape(len(x),-1)@self.joint.w
    def update(self,x,y,p):
        self.errors=.8*self.errors+((p-y[:,None])**2).mean((0,2))
        for j,m in enumerate(self.maps):m.update(x[:,j],y)
        self.joint.update(x.reshape(len(x),-1),y)
