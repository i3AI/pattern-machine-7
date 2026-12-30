import numpy as np
from pm7.integrated.r626.local import inputs,targets,sides,corners,low
def add(x):return np.column_stack([x,np.ones(len(x))])
class Reader:
    def __init__(self,n):
        self.G=np.zeros((n+1,n+1));self.H=np.zeros((n+1,4));self.W=self.H.copy()
    def fit(self,x,y):
        r=add(x)
        self.G=.98*self.G+r.T@r;self.H=.98*self.H+r.T@y
        self.W=np.linalg.solve(self.G+np.eye(len(self.G)),self.H)
def update_signal(bits,mean,err,W,arm):
    # Removing bit i subtracts bits[:,i] * W[i] from prediction.
    value=2*bits*(err@W.T)/4-(W**2).mean(1)
    if arm==1:value=np.roll(value,len(value)//2,0)
    if arm==3:return (1-mean**2)*(-2*err@W.T/4+2*bits*(W**2).mean(1))
    return (bits-mean)*value
class Cell:
    def __init__(self,W,arm):
        self.W=W.copy();self.arm=arm;self.m=0.;self.v=0.;self.t=0
    def send(self,x,u):
        self.x=add(x);self.mean=np.tanh(self.x@self.W)
        return np.where(u<(1+self.mean)/2,1.,-1.)
    def learn(self,bits,pred,y,W):
        if self.arm==2:return
        grad=self.x.T@update_signal(bits,self.mean,pred-y,W[:-1],self.arm)/len(bits)
        self.t+=1;self.m=.9*self.m+.1*grad;self.v=.999*self.v+.001*grad**2
        self.W+=.01*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
def stream(y,k):
    rng=np.random.default_rng([627,k])
    A,B,C=[rng.normal(size=(n+1,4))/np.sqrt(n) for n in (8,32,64)]
    small=[Cell(A,j) for j in range(4)]
    big=[Cell(B,j) for j in range(4)]+[Cell(C,0)]
    dims=[4]*6+[64]
    first=[Reader(4) for _ in small]
    second=[Reader(d) for d in dims];probe=[Reader(d) for d in dims]
    queue=[]
    for t in range(3,len(y),4):
        if t>=7:
            Y=low(y,t-4);Z=targets(y,t-2,4,sides).reshape(-1,4)
            for c,r,x,q in zip(small,first,lower,p1):
                c.learn(x,q,Y,r.W);r.fit(x,Y)
            for j,(r,x,q) in enumerate(zip(second,upper,p2)):
                if j<5:big[j].learn(x,q,Z,r.W)
                r.fit(x,Z)
        if t>=11:
            Y=targets(y,t-3,4,corners).reshape(-1,4)
            for r,x in zip(probe,queue.pop(0)):r.fit(x,Y)
        X=inputs(y,t);x=X.reshape(-1,8)
        a=rng.random((len(x),4));b=rng.random((49,4))
        lower=[c.send(x,a) for c in small]
        upper=[c.send(v.reshape(49,32),b) for c,v in zip(big,lower)]
        upper.extend([big[-1].send(X,b),X.reshape(49,2,4,2,4).mean((2,4)).reshape(49,4),X])
        queue.append(upper)
        def predict(rs,vs):return np.stack([add(v)@r.W for r,v in zip(rs,vs)])
        p1=predict(first,lower);p2=predict(second,upper);p5=predict(probe,upper)
        yield t,(p1,p2,p5),X,lower,upper,first
