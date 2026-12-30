from pm7.integrated.r816.unit import *

def summarize(X,Y,s,x,y):
    weights=[]
    for j in range(4):
        a=x[s==j].reshape(-1,4);b=y[s==j].reshape(-1,4)
        weights.append(np.linalg.solve(a.T@a+max(.01*len(a),1e-8)*np.eye(4),a.T@b))
    return X,Y,s,x,y,np.stack(weights),cue(X)

def rank(blocks):
    X,Y,s,x,y=[v[-64:] for v in blocks[-1][:5]]
    W=np.stack([b[5] for b in blocks[:-1]])
    costs=np.stack([np.mean((x[s==j]@W[:,j,None]-y[s==j])**2,(1,2,3)) if (s==j).any() else np.zeros(len(W)) for j in range(4)])
    moment=np.linalg.norm(np.stack([b[6] for b in blocks[:-1]])-cue(X),axis=1)
    score=np.vstack([costs,np.repeat(np.stack([costs.mean(0),-np.arange(len(W)),moment]),4,axis=0)])
    return np.sort(np.argsort(score,axis=1,kind='stable')[:,:16],axis=1)

class Continuous:
    def __init__(self):
        self.h=np.zeros((16,4,4));self.d=None
        self.loss=np.zeros((16,2));self.route=np.zeros(16,int)
        self.queue=[];self.index=0
    def refresh(self):
        ids=rank(self.queue)
        fits=[];cache={}
        for j,row in enumerate(ids):
            key=tuple(row)
            if key not in cache:
                X,Y,s,x,y=[np.concatenate([self.queue[i][k] for i in row]) for k in range(5)]
                z=halves(np.concatenate([X,x[:,None]],1),np.concatenate([Y,y[:,None]],1))
                a,d,h=learn(z,s,None)
                A,D=links(send(z,s,(a,d,h)),s)
                cache[key]=a,d,h,A,D.reshape(4,4),fit_direct(X,Y,s,x,y)
            fits.append(cache[key])
        a,d,h,A,D,W=map(np.stack,zip(*fits))
        if self.d is not None:
            sign=np.where((self.d*d).sum(2)<0,-1.,1.)
            d*=sign[:,:,None];A*=sign[:,:4,None]*sign[:,None,4:]
        self.a,self.d,self.std,self.A,self.D,self.W=a,d,h,A,D,W
        self.h*=D
        self.route=self.loss.argmin(1);self.loss.fill(0)
        return ids+self.index-len(self.queue)
    def read(self,j,x):
        a=x@self.a[:,4+j].reshape(-1,4,4)
        d=(x@self.d[:,4+j].reshape(-1,4,4))*self.std[:,4+j,None,None]
        return a+d*(self.v[:,j]+(self.h[:,:,j]*self.u[:,:,j]).sum(1))[:,None,None],d
    def revise(self,j,err,d):
        u=self.u[:,:,j]
        self.h[:,:,j]+=u*((err*d).sum((1,2))/(1+(u*u).sum(1)*(d*d).sum((1,2))))[:,None]
    def step(self,X,Y,s,x,y,t,q):
        m=((halves(X,Y).mean(1)-self.a[:,:4])*self.d[:,:4]).sum(2)/self.std[:,:4]
        self.v=np.einsum('ni,nij->nj',m,self.A)
        self.u=self.D*m[:,:,None];self.h*=.9
        f=np.concatenate([X.ravel(),Y.ravel()])
        def direct(j,z):return (f@self.W[:,j,:128])[:,None,:]+z@self.W[:,j,128:]
        local,d=self.read(s,x)
        rows=np.arange(4)*4+s
        self.loss[rows]+=np.stack([np.square(local[rows]-y).mean((1,2)),np.square(direct(s,x)[rows]-y).mean((1,2))],1)
        self.revise(s,y-local,d)
        rows=np.arange(4)*4+t
        O=self.read(t,q)[0][rows];R=direct(t,q)[rows]
        selected=np.where(self.route[rows,None,None]==0,O,R)
        return np.concatenate([selected,O[:1],R[:1]])
    def observe(self,t,q,answer):
        x=q.repeat(4,axis=0)[:,None,:]
        P,d=self.read(t,x)
        self.revise(t,answer.repeat(4,axis=0)[:,None,:]-P,d)
    def finish(self,b):
        self.queue.append(summarize(*b))
        if len(self.queue)>64:self.queue.pop(0)
        self.index+=1
