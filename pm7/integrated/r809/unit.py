from pm7.integrated.r807.unit import *

class State:
    def __init__(self,b):
        self.b=b
        a,_,C,_=b.high.stats[0].centered()
        d=b.high.basis(0)[0]
        self.A=a.reshape(4,4);self.D=(d*np.sqrt(d@C@d)).reshape(4,4)
        self.h=np.zeros(5)
    def maps(self,v):
        b=self.b
        a=b.mean[1]+((v@self.A)*b.std[1])[:,None]*b.basis[1]
        d=((v@self.D)*b.std[1])[:,None]*b.basis[1]
        return a.reshape(4,4,4),d.reshape(4,4,4)
    def revise(self,a,d,y,mask):
        h=self.h[:,None,None]
        self.h+=mask*(d*(y-a-h*d)).sum((1,2))/(1+(d*d).sum((1,2)))
    def read(self,j,q):
        a,d=self.M
        return q@a[j],q@d[[j,j,j,(j+1)%4,j]]
    def choose(self,v,s,x,y,t,q):
        self.M=self.maps(v);self.h*=np.array([.9,0,0,.9,.9])
        self.revise(*self.read(s,x),y,np.array([1,1,0,1,0]))
        a,d=self.M
        return q@a[t]+self.h[:,None,None]*(q@d[t])
    def observe(self,t,q,y):
        self.revise(*self.read(t,q),y,np.array([1,0,0,1,1]))
