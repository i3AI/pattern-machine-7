import numpy as np
from pm7.integrated.r798.unit import Model,Frame,embed,choose,chain,inspect,answer

class Learner(Model):
    def __init__(self):
        super().__init__(13)
        self.mu=np.full(64,.5);self.m=np.full((13,64),-1)
        self.group=np.zeros(13,bool);self.gate=np.ones(13,bool);self.frame=None
    def maps(self,p):
        if self.gate.all():return chain(p,self.m)
        return super().maps(p)
    def update(self,a,X,Y):
        use=np.ones(13,bool)
        if self.frame is not None:
            def error(M):
                j=M[a]
                pred=np.where(j<0,self.mu,np.take_along_axis(X,j,1))
                return (pred-Y)**2
            d=error(self.frame.decode(np.arange(13)[:,None,None])[:,0])-error(self.m)
            for k in range(13):
                z=d[a==k]
                if np.isfinite(z).any():use[k]=np.nanmean(z)>.01
        self.add(a,X,Y)
        self.mu=self.sum/np.maximum(1,self.n)
        n,x,y,xx,yy,xy=self.stats.transpose(1,0,2,3)
        N=np.maximum(1,n)
        corr=np.where(n>=16,(xy-x*y/N)/np.sqrt(np.maximum((xx-x*x/N)*(yy-y*y/N),1e-12)),0)
        self.m=np.where(corr.max(1)>.65,corr.argmax(1),-1)
        self.group=choose(self.m);self.frame=None;self.gate=use
        if self.group.any():
            f=Frame(embed(self.m[self.group],-1),self.m)
            if np.isfinite(f.radius2) and f.radius2>=1e-12:self.frame=f
    def state(self):
        return np.column_stack([self.m,self.group,self.gate])

def decide(models,x,p,q,order):
    ix=np.arange(len(x));active,random=models
    m=active.maps(p)[ix,:,q]
    M=[m,random.maps(p)[ix,:,q],chain(p,active.m)[ix,:,q],m,m,m]
    out=[]
    for j,(g,mode) in enumerate(zip(M,['Request','Request','Request','Random','Shift','Request'])):
        A=inspect(g,order,mode)
        V=x[ix[:,None],A]
        pred=answer(g,A,V,models[int(j==1)].mu[q])
        out.append(np.column_stack([g,A,V,pred]))
    return np.stack(out,1)
