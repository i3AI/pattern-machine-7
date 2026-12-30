import numpy as np
class Cell:
    def __init__(self,r,n,d=4):
        self.v=r.normal(0,.1,(n,d))
    def read(self,a,b):
        return (self.v[a]*self.v[b]).sum(-1)
    def update(self,a,b,target):
        step=.04*(target-self.read(a,b))
        g=np.zeros_like(self.v)
        for i,j in [(a,b),(b,a)]:
            np.add.at(g,i,step[...,None]*self.v[j])
        self.v+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        self.v/=np.maximum(1,np.linalg.norm(self.v,axis=1,keepdims=True))
class Net:
    def __init__(self,k):
        r=np.random.default_rng([699,k,1])
        self.base=Cell(r,64);self.cells=[Cell(r,32,d) for d in [4,4,4,12]]
        self.S=np.zeros((32,32));self.N=self.S.copy()
    def learn(self,z,x,y,mate):
        pair=(x*y).mean(2);err=pair-self.base.read(z,z+32)
        i=z[:,::2];j=z[:,1::2];ok=mate[i]!=j
        for cell,val in zip(self.cells,[err,pair,y.mean(2),pair]):
            t=(val[:,::2]*val[:,1::2])[ok]
            cell.update(i[ok],j[ok],t)
            if cell is self.cells[0]:
                for a,b in [(i,j),(j,i)]:
                    np.add.at(self.S,(a[ok],b[ok]),t);np.add.at(self.N,(a[ok],b[ok]),1)
        self.base.update(np.repeat(z,4,1),np.repeat(z,4,1)+32,(x*y).reshape(len(z),-1))
    def predict(self,z,x,y,bias,role,grp):
        a=z[:,0];b=z[:,1:];m=self.base.read(z,z+32)
        low=m[:,0];v=(x[:,1:]*y[:,1:]).mean(2);e=v-m[:,1:]
        W,F,R,T=[c.read(a[:,None],b) for c in self.cells]
        known=.49*role[a,None]*role[b]*(grp[a,None]==grp[b])
        links=np.stack([W,W*0,F,R,(self.S/np.maximum(1,self.N))[a[:,None],b],W,known,T])
        values=np.stack([e,e,v,y[:,1:].mean(2),e,np.roll(e,1,axis=0),v-.7*bias[b],v])
        base=np.stack([low,low,low,low,low,low,.7*bias[a],low*0])
        q=np.clip(base+(links*values).sum(2)/np.maximum(1,abs(links).sum(2)),-1,1)
        return q*x[None,:,0,-1],links,values,base,m
