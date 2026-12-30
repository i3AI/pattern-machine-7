from pm7.integrated.r813.unit import *

class Actor:
    def __init__(self,blocks):
        self.ready=bool(blocks);self.h=np.zeros(16);self.choice=0
        if not blocks:return
        last=blocks[-1]
        self.h=last['h'].copy()
        self.choice=np.mean([d['loss'] for d in blocks[-4:]],0).argmin()
        X,Y,s,x,y=[np.concatenate([d[key] for d in blocks]) for key in ['X','Y','s','x','y']]
        z=halves(np.concatenate([X,x[:,None]],1),np.concatenate([Y,y[:,None]],1))
        self.code=learn(z,s,last['basis'])
        self.A,self.D=links(send(z,s,self.code),s)
        self.h*=self.D
        self.a,self.d,self.scale=self.code
        self.W=fit_direct(X,Y,s,x,y)
    def step(self,X,Y,s,x,y,t,q):
        if not self.ready:return np.zeros((2,4,4)),np.zeros(2)
        f=np.r_[X.ravel(),Y.ravel()]
        def direct(j,u):return f@self.W[j,:128]+u@self.W[j,128:]
        m=((halves(X,Y).mean(1)-self.a[:4])*self.d[:4]).sum(1)/self.scale[:4]
        self.v=m@self.A;self.u=self.D.reshape(4,4)*m[:,None]
        self.h*=.9
        local=self.predict(s,x)
        loss=np.array([np.mean((local-y)**2),np.mean((direct(s,x)-y)**2)])
        self.update(s,x,y)
        return np.stack([self.predict(t,q),direct(t,q)]),loss
    def predict(self,j,x):
        return x@(self.a[4+j]+self.d[4+j]*self.scale[4+j]*(self.v[j]+self.h[j::4]@self.u[:,j])).reshape(4,4)
    def update(self,j,x,y):
        if not self.ready:return
        d=x@self.d[4+j].reshape(4,4)*self.scale[4+j]
        u=self.u[:,j]
        self.h[j::4]+=u*((y-self.predict(j,x))*d).sum()/(1+(u@u)*(d*d).sum())
    def execute(self,j,q,T,O):
        p=O[self.choice,:,0].argmax()
        self.update(j,q[p],T[p])
def fit_direct(X,Y,s,x,y):
    F=np.concatenate([X.reshape(len(X),64),Y.reshape(len(Y),64)],1)
    U=np.concatenate([np.broadcast_to(F[:,None],(len(X),4,128)),x],2)
    W=np.zeros((4,132,4))
    for j in range(4):
        a=U[s==j].reshape(-1,132);b=y[s==j].reshape(-1,4)
        if len(a):W[j]=np.linalg.solve(a.T@a+.01*len(a)*np.eye(132),a.T@b)
    return W
def cue(X):return np.array([X.mean(),(X*X).mean()])
class Store:
    def __init__(self,mode):
        self.mode=mode;self.blocks=[]
    def fetch(self,c,task):
        good=[d for d in self.blocks if self.mode=='fifo' or
            (self.mode=='label' and d['task']==task) or
            (self.mode=='common' and np.linalg.norm(d['cue']-c)<=.25)]
        return good[-16:]
    def add(self,b):
        self.blocks.append(b)
        if self.mode=='label':
            ids=[i for i,d in enumerate(self.blocks) if d['task']==b['task']]
            if len(ids)>16:self.blocks.pop(ids[0])
            return
        if len(self.blocks)<=32:return
        if self.mode=='common':
            C=np.stack([d['cue'] for d in self.blocks])
            i,j=np.triu_indices(len(C),1)
            self.blocks.pop(i[np.argmin(((C[i]-C[j])**2).sum(1))])
        else:self.blocks.pop(0)
