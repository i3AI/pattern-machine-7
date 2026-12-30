import numpy as np
from pm7.integrated.r493.reciprocal import Sensors,vec,cap

class Trust:
    def __init__(self,n):
        self.s=Sensors(n)
        self.W=np.zeros((n,8,81))
        self.R=self.W.copy()
        self.G=np.tile(np.eye(81),(n,1,1))
        self.C=np.zeros((n,81,8))
        self.X=np.empty((n,64,81))
        self.Y=np.empty((n,64,8))
        self.blocks=[]
        self.loss=np.ones((2,n))
        self.delay=np.full((512,n),.5)
        self.i=0

    def tick(self,x,a,y):
        j=self.i%64
        B=self.s.B
        z=vec(B.swapaxes(1,2),np.nan_to_num(x))
        F=self.X[:,j]
        F[:,0]=1
        F[:,1:9]=z
        F[:,9:17]=a
        F[:,17:]=(a[:,:,None]*z[:,None]).reshape(len(a),64)
        state=vec(self.W,F)
        long=vec(B,state)
        recent=vec(B,vec(self.R,F))
        w=1/(1+((self.loss[1]+1e-8)/(self.loss[0]+1e-8))**4)
        old=self.delay[self.i%512].copy()
        self.delay[self.i%512]=w
        out=np.stack([long,recent,(long+recent)/2,long+w[:,None]*(recent-long),long+old[:,None]*(recent-long)])
        errors=np.nanmean((out-y)**2,axis=2)
        self.loss+=(errors[:2]-self.loss)/64
        self.Y[:,j]=vec(B.swapaxes(1,2),np.nan_to_num(y))*(8/6)
        self.s.update(a+cap(state-vec(self.W[:,:,9:17],a)),y)
        self.i+=1
        if j==63:
            g=self.X.swapaxes(1,2)@self.X
            c=self.X.swapaxes(1,2)@self.Y
            self.G+=g
            self.C+=c
            self.blocks=(self.blocks+[(g,c)])[-4:]
            self.W=np.linalg.solve(self.G,self.C).swapaxes(1,2)
            self.R=np.linalg.solve(sum(b[0] for b in self.blocks)+np.eye(81),sum(b[1] for b in self.blocks)).swapaxes(1,2)
        return out,errors,w

