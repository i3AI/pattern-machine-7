import numpy as np
from pm7.integrated.r667.system import Network
from pm7.integrated.r669.system import new
class System:
    def __init__(self,k,w):
        self.net=Network(k+300,w,0)
        self.readers=[[new(n,1) for _ in range(2)] for n in (6,6,w)]
        self.maps=[[new(n,n) for _ in range(2)] for n in (6,w)]
    def predict(self,x,t):
        v=self.net.predict(x[:256]);z=v[0]
        if t==512:self.fixed=[l.w.copy() for l in self.maps[0]]
        W=[np.column_stack([l.w for l in pair]) for pair in self.readers]
        m,r=[[l.w for l in pair] for pair in self.maps]
        now=[];f=[];latent=[]
        for a,B,D in [(z,W[0],m),(z,W[0],getattr(self,'fixed',m)),(z,W[1],m),(x[:256],W[2],r)]:
            g=np.stack([a@l for l in D],1)
            now.append(a@B);latent.append(g)
            f.append(np.stack([g[:,i]@B for i in (0,1)],2).reshape(256,4))
        now.insert(1,np.zeros((256,2)));now.append(np.zeros((256,2)))
        f.insert(1,v[1]);f.append(np.zeros((256,4)))
        return v,np.stack(now,1),np.stack(f,1),latent
    def update(self,t,x,v,target,y,q):
        b=t//128%2;z=x@self.net.sender.w
        for a,row in zip([z,x],self.maps):
            for h,l in zip((2,8),row):l.update(a[:256],np.sign(a[h:h+256]-a[:256]@l.w))
        for a,pair in zip([z[2:258],z[:256],x[2:258]],self.readers):
            l=pair[b];l.update(a,np.sign(target[:,2*b:2*b+1]-a@l.w))
        self.net.adapt(x[:256],v,t,target,y,q)
