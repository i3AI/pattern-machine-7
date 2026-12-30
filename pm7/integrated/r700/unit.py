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
    def __init__(self,k,mate,perm):
        r=np.random.default_rng([700,k,1])
        import copy
        a=Cell(r,64);b=Cell(r,32)
        self.low=[copy.deepcopy(a) for _ in range(4)]
        self.high=[copy.deepcopy(b) for _ in range(6)]
        self.choice=np.tile(np.random.default_rng([700,k,6]).integers(32,size=32),(4,1))
        self.choice[3]=perm
        self.mate=mate
        self.score=np.zeros((3,32,32))
        self.sum=np.zeros(32);self.count=np.full(32,2.)
        self.S=np.zeros((32,32));self.N=self.S.copy()
    def learn(self,z,x,y):
        i=z[:,::2];j=z[:,1::2];ok=self.mate[i]!=j
        def teach(cell,v):
            t=(v[:,::2]*v[:,1::2])[ok]
            cell.update(i[ok],j[ok],t)
            return t
        for a in range(4):
            v=x[np.arange(len(z))[:,None],self.choice[a,z]]*y
            pair=v.mean(2);err=pair-self.low[a].read(z,z+32)
            t=teach(self.high[a],err)
            self.low[a].update(np.repeat(z,4,1),np.repeat(z,4,1)+32,v.reshape(len(z),-1))
            if a==0:
                teach(self.high[4],pair-self.sum[z]/self.count[z])
                teach(self.high[5],pair)
                np.add.at(self.sum,z,v.sum(2));np.add.at(self.count,z,4)
                for h,l in [(i,j),(j,i)]:
                    np.add.at(self.S,(h[ok],l[ok]),t);np.add.at(self.N,(h[ok],l[ok]),1)
        dx=x[:,:,1:]*x[:,:,:-1];dy=y[:,:,1:]*y[:,:,:-1]
        for a,(u,v) in enumerate([(dy,dx),(y,x),(dy,np.roll(dx,1,0))]):
            np.add.at(self.score[a],z,u@v.transpose(0,2,1))
        self.choice[:3]=self.score.argmax(2);self.choice[1]=abs(self.score[1]).argmax(1)
    def predict(self,z,x,y,now):
        i=z[:,0];b=z[:,1:];P=[];details=[]
        for a in range(8):
            h=a if a<4 else 0
            lookup=self.choice[h,z]
            first=x[np.arange(len(z))[:,None],lookup[:,1:]]
            m=self.sum[z]/self.count[z] if a==4 else self.low[h].read(z,z+32)
            pair=(first*y[:,1:]).mean(2)
            e=pair if a==6 else pair-m[:,1:]
            if a==7:w=(self.S/np.maximum(1,self.N))[i[:,None],b]
            elif a==5:w=np.zeros_like(e)
            else:w=self.high[5 if a==6 else a].read(i[:,None],b)
            q=np.clip(m[:,0]+(w*e).sum(1)/np.maximum(1,abs(w).sum(1)),-1,1)
            P.append(q*now[np.arange(len(z)),lookup[:,0]])
            details.append((lookup,m,e,w))
        return np.stack(P),details
