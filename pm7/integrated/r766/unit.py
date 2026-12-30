import numpy as np
from pm7.integrated.r763.unit import Unit as Reference

def bias(X):return np.column_stack([X,np.ones(len(X))])

class Head:
    def __init__(self,d):
        self.G=np.eye(d)*.5;self.C=np.zeros((d,16));self.P=None
    def issue(self,X,Y):
        B=np.linalg.solve(self.G,self.C)
        A=X[:-1];V=Y[1:]
        if self.P is not None:A=np.vstack([self.P,A]);V=Y
        self.P=X[-1].copy()
        self.G+=A.T@A;self.C+=A.T@V
        return X@B,B

def forward(x,last,W):
    X=[];Z=[]
    z=np.vstack([last,x[:-1]])
    for j,b in enumerate(W):
        a=bias(np.column_stack([z,x]) if not j else z.reshape(-1,8))
        z=np.tanh(a@b);X.append(a);Z.append(z)
    return X,Z

def adjoint(mode,X,Z,D,W):
    G=[None]*3;back=None
    for j in (2,1,0):
        g=D[j]
        if back is not None and mode!='Local':
            g=g+(np.roll(back,len(g)//2,axis=0) if mode=='Shift' else back)
        a=g*(1-Z[j]**2)
        G[j]=X[j].T@a
        if j:back=(a@W[j][:-1].T).reshape(-1,4)
    return G

class Unit:
    def __init__(self,mode,k):
        self.mode=mode;self.t=0;self.tail=np.zeros((4,16))
        rng=np.random.default_rng([766,k])
        self.W=[np.vstack([rng.normal(size=(d,4))/np.sqrt(d),np.zeros(4)]) for d in (32,8,8)]
        self.m=[w*0 for w in self.W];self.v=[w*0 for w in self.W]
        self.heads=[Head((d+1)*16+1 if mode=='Flat' else 5) for d in [1,2,4]]
        if mode=='Reference':self.ref=Reference('Predict',k)
    def block(self,x):
        if self.mode=='Reference':return self.ref.block(x)[0],None
        flat=self.mode=='Flat';history=np.vstack([self.tail,x])
        if not flat:X,Z=forward(x,self.tail[-1],self.W)
        self.tail=x[-4:].copy()
        out=[];D=[]
        for j,h in enumerate(self.heads):
            d=2**j;y=x[d-1::d]
            if flat:
                a=history[np.arange(d+3,68,d)[:,None]+np.arange(-d,1)].reshape(len(y),-1)
            else:a=Z[j]
            p,B=h.issue(bias(a),y)
            out.append(p.clip(0,1))
            if not flat:D.append(np.vstack([(p[:-1]-y[1:])@B[:-1].T/(len(y)-1),np.zeros(4)]))
        if flat:return out,None
        state=np.vstack(self.W)
        if self.mode!='Fixed':
            self.t+=1
            for j,g in enumerate(adjoint(self.mode,X,Z,D,self.W)):
                self.m[j]=.9*self.m[j]+.1*g
                self.v[j]=.999*self.v[j]+.001*g*g
                self.W[j]-=.01*(self.m[j]/(1-.9**self.t))/(np.sqrt(self.v[j]/(1-.999**self.t))+1e-8)
        return out,(state,np.vstack(Z))

