import numpy as np

class Fit:
    def __init__(self,d,m):
        self.a=np.zeros((d,d));self.b=self.w=np.zeros((d,m))
    def update(self,x,y):
        self.a=.9*self.a+x.T@x
        self.b=.9*self.b+x.T@y
        self.w=np.linalg.solve(self.a+np.eye(len(self.a)),self.b)

class Unit:
    def __init__(self,k):
        self.rng=np.random.default_rng([781,k,2])
        self.head=[[Fit(18,16) for _ in range(7)] for _ in range(2)]
        self.gate=Fit(7,1);self.cut=np.zeros(3)
        self.h=np.zeros((7,16));self.age=np.zeros(7,int);self.expected=np.zeros(16)
    def block(self,x):
        w=self.head[0][0].w
        direct=(x@self.head[0][-1].w[:16]+self.head[0][-1].w[-1]).clip(0,1)
        surprise=((x-np.vstack([self.expected,direct[:-1]]))**2).mean(1)
        self.expected=direct[-1]
        cand=(x@w[:16]+w[-1]).clip(0,1)
        rand=np.zeros(64,bool);rand[self.rng.choice(64,16,False)]=True
        left=np.full(3,16);features=[];scores=[];old=[];state=[];mask=[]
        for t,z in enumerate(x):
            self.age+=1
            stale=(self.h[0]@w[:16]+w[-1]).clip(0,1)
            old.append(stale)
            change=((self.h[[0,4]]-z)**2).mean(1)
            f=[1,z@z/16,self.h[0]@self.h[0]/16,change[0],surprise[t],np.mean((cand[t]-stale)**2),self.age[0]/16]
            features.append(f)
            s=np.array([f@self.gate.w[:,0],surprise[t],change[1]])
            scores.append(s)
            a=((s>self.cut)|(left==64-t))&(left>0);left-=a
            send=np.array([a[0],t%4==0,rand[t],a[1],a[2],a[0],True])
            self.h[send]=z;self.h[5]=0;self.age[send]=0
            state.append(np.column_stack([self.h,self.age/16,np.ones(7)]));mask.append(send)
        self.cut=np.quantile(scores,.75,0)
        gain=((np.array(old[:-1])-x[1:])**2-(cand[:-1]-x[1:])**2).mean(1)
        self.gate.update(np.array(features[:-1]),gain[:,None])
        p=[];b=np.array(state)
        for delay,models in zip([1,4],self.head):
            p.append(np.stack([b[:,j]@m.w for j,m in enumerate(models)],1).clip(0,1))
            for j,m in enumerate(models):m.update(b[:-delay,j],x[delay:])
        return np.stack(p,1),np.array(mask),b
