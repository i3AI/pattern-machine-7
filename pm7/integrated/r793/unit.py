import numpy as np
class Fit:
    def __init__(self):
        self.n=0;self.x=np.zeros(36);self.y=self.x.copy();self.xx=self.x.copy();self.yy=self.x.copy();self.xy=np.zeros((36,36))
    def add(self,x,y):
        self.n+=1;self.x+=x;self.y+=y;self.xx+=x*x;self.yy+=y*y;self.xy+=np.outer(x,y)
    def mapping(self):
        n=max(self.n,1)
        r=(self.xy-np.outer(self.x,self.y)/n)/np.sqrt(np.maximum(np.outer(self.xx-self.x**2/n,self.yy-self.y**2/n),1e-12))
        return np.where(r.max(0)>.65,r.argmax(0),36)
    def mean(self):
        return self.y/self.n if self.n else np.full(36,.5)
class Camera:
    def __init__(self):
        self.links=[Fit() for _ in range(4)]
        self.direct={};self.total=Fit()
    def train(self,walk,views):
        for a,v in zip(walk,views):
            for i,key in enumerate(a):self.links[key].add(v[i],v[i+1])
            self.direct.setdefault(tuple(a),Fit()).add(v[0],v[-1]);self.total.add(v[0],v[-1])
    def maps(self):return np.stack([f.mapping() for f in self.links])
    def predict(self,x,plans):
        v=np.broadcast_to(x[:,None],plans.shape[:2]+(36,))
        maps=self.maps();mu=np.stack([f.mean() for f in self.links])
        for a in plans.transpose(2,0,1):
            M=maps[a];v=np.where(M<36,np.take_along_axis(v,np.minimum(M,35),2),mu[a])
        return v
    def table(self,x,plans):
        assert all(tuple(a) not in self.direct for a in plans.reshape(-1,4))
        return np.broadcast_to(self.total.mean(),plans.shape[:2]+(36,))
