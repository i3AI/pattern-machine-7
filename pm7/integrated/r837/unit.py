from pm7.integrated.r836.unit import *

def restore(D):
    agent=Learner()
    for key in vars(agent):setattr(agent,key,D[key].copy())
    return agent

class Directions:
    def __init__(self,base):
        self.history=np.zeros((2,12,25))
        self.past=np.zeros((2,25))
        self.slow=np.zeros((2,25,51))
        self.queue=np.zeros((4,12,25))
        self.side=np.repeat(base.side[1:2],4,axis=0)
        self.cross=np.zeros((4,12));self.power=np.zeros((4,12))
    def step(self,obs,mask,F,original,q):
        a=np.column_stack([self.history.transpose(1,0,2).reshape(12,50),np.ones(12)])
        b=np.tile(vector(self.past),(12,1))
        proposal=np.stack([a@self.slow[0].T,self.queue[0],self.history[1],b@self.slow[1].T])
        out=[];gain=[];changes=[]
        for i,m in enumerate(mask):
            z=proposal@q[i]
            g=np.clip(self.cross/(.1+self.power),0,1)
            p=np.clip(F[i]+g*z,0,1)
            d=np.where(m,obs[i]-p,0.)
            f=np.clip(p+np.einsum('kij,kj->ki',self.side,d),0,1)
            c=np.where(m,p,f)
            out.append(np.stack([c[0],original[i,1],c[1],c[2],c[3],original[i,4]]))
            gain.append(g);changes.append(z)
            self.cross[:,m]=.98*self.cross[:,m]+z[:,m]*(obs[i,m]-F[i,m])
            self.power[:,m]=.98*self.power[:,m]+z[:,m]**2
            for w,x,y in zip(self.side,d,f):
                adjust(w,x,np.where(m,obs[i]-y,0.))
                np.fill_diagonal(w,0)
        target=np.where(mask,obs-F,0.).T@q/mask.sum(0)[:,None]
        for w,x,p in zip(self.slow,[a,b],proposal[[0,3]]):
            for u,v in zip(x,target-p):adjust(w,u,v)
        self.history[0]=self.history[1];self.history[1]=target
        self.past[0]=self.past[1];self.past[1]=q.mean(0)
        self.queue[:-1]=self.queue[1:];self.queue[-1]=proposal[0]
        return np.stack(out),np.stack(gain),np.stack(changes),proposal,target

def continuation(base,y,m):
    top=Directions(base)
    x=np.where(m,y,0.)
    context=np.vstack([base.raw[-2:],np.where(m,y-.5,0.)])
    q=np.column_stack([context[:-2],context[1:-1],np.ones(len(y))])
    initial=advance(base,y,m)
    rows=[]
    for i in range(0,len(y),4):
        j=slice(i,i+4)
        rows.append(top.step(x[j],m[j],initial['F'][j],initial['P'][j],q[j]))
    p,g,z,s,t=map(np.stack,zip(*rows))
    return dict(P=p.reshape(-1,6,12),G=g.reshape(-1,4,12),Z=z.reshape(-1,4,12),
                S=s,T=t,Q=q,F=initial['F'],**vars(base),**{'top_'+name:v for name,v in vars(top).items()})
