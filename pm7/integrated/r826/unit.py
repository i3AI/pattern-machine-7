from pm7.integrated.r823.unit import *

def features(agent,X,Y):
    z=halves(X,Y).mean(2)
    m=((z[:,None]-agent.a[:,:4])*agent.d[:,:4]).sum(3)/agent.scale[:,:4]
    F=np.column_stack([X.reshape(len(X),64),Y.reshape(len(X),64)])
    return m,F,z.reshape(len(X),64)

def upper(f,s,y):
    n=len(s)
    F=np.pad(f,((0,0),(0,128-f.shape[1])))
    X=F[:n,:64].reshape(-1,4,4,4)
    Y=F[:n,64:].reshape(-1,4,4,4)
    q=np.ones((n,4,4))
    W=fit_direct(X,Y,s,q,q*y[:,None,None])
    return np.column_stack([F[n:],np.ones((len(F)-n,4))])@W[:,:,0].T

class Loop:
    def __init__(self,a):
        self.h=a.h[0:1].copy()
        self.A=a.A
        self.D=a.D.reshape(-1,4,4)
        self.d=2*a.d[:,4:].reshape(-1,4,4,4)*a.scale[:,4:,None,None]
        self.base=2*a.a[:,4:].reshape(-1,4,4,4)
        self.g=(self.d**2).sum((2,3))
        c=a.score[0]/a.n
        w=np.exp(-(c-c.min((1,2),keepdims=True))/.05)
        self.w=(w/w.sum((1,2),keepdims=True)).transpose(1,0,2)
        self.dc=(self.base*self.w[:,:,0,None,None]+2*a.W[:,:,128:]*self.w[:,:,1,None,None]).sum(0)
        self.W=(a.W[:,:,:128]*self.w[:,:,1,None,None]).sum(0)
        self.dw=self.d*self.w[:,:,0,None,None]
    def forecast(self,h,m,F):
        u=m[:,:,None]*self.D
        v=np.einsum('mi,mij->mj',m,self.A)+(h*u).sum(2)
        p=self.dc+(F@self.W)[:,None,:]+np.einsum('pmj,mjkl->pjkl',v,self.dw)
        return p,v,u
    def observe(self,h,v,u,s,y):
        j=np.arange(len(s))
        b=self.base.transpose(1,0,2,3)[s]
        d=self.d.transpose(1,0,2,3)[s]
        err=y[:,None]-b-d*v[j,:,s,None,None]
        f=u.transpose(2,0,1)[s]
        add=(err*d).sum((2,3))/(1+self.g.T[s]*(f*f).sum(2))
        out=h.copy()
        out[j,:,:,s]+=f*add[:,:,None]
        return out
    def run(self,X,Y,T,random):
        # X and Y here are tuples of features for current and later views.
        M,F,Z=X
        L,G,_=Y
        n=2048
        recent=np.zeros(4);train=[];P=[];A=[];R=[];now=[];shadow=[]
        for i in range(len(F)):
            if i==n:
                later,instant=np.array(train).T
                scores=[upper(f,random[:n],later) for f in (M.reshape(len(M),64),F,Z)]
                scores.append(upper(M.reshape(len(M),64),random[:n],instant))
                self.h=np.repeat(self.h,7,axis=0)
                recent=np.tile(recent,(7,1))
            h=.9*self.h
            p,v,u=self.forecast(h,M[i],F[i])
            if i<n:s=random[i:i+1]
            else:
                a,b,c,d=[z[i-n] for z in scores]
                ranks=np.stack([a,b,c,d,recent[4],np.eye(4)[random[i]],a])
                s=ranks.argmax(1)
                A.append(s);R.append(ranks);now.append(p)
            y=T[i,0,s]
            new=self.observe(h,v,u,s,y)
            if i>=n:new[-1]=h[-1]
            self.h=new*.9**4
            future=self.forecast(self.h,L[i],G[i])[0]
            other=self.forecast(h*.9**4,L[i],G[i])[0]
            j=np.arange(len(s))
            error=((p[j,s]-y)**2).mean((1,2))
            if i<n:
                actual=T[i,1,s]
                savings=((other[j,s]-actual)**2-(future[j,s]-actual)**2).mean()
                train.append([savings,error[0]])
                recent[s]=.85*recent[s]+.15*error
            else:
                recent[j,s]=.85*recent[j,s]+.15*error
                P.append(future);shadow.append(other)
        return dict(P=P,A=A,R=R,now=now,shadow=shadow,train=train)

