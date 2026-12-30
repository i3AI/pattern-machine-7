import numpy as np
from pm7.integrated.r797.unit import choose,Frame,embed,chain,decode

class Model:
    def __init__(self,n):
        self.stats=np.zeros((n,6,64,64));self.n=np.zeros(64);self.sum=np.zeros(64)
    def add(self,a,X,Y):
        self.n+=np.isfinite(Y).sum(0);self.sum+=np.nansum(Y,0)
        for k in np.unique(a):
            u,v=X[a==k],Y[a==k]
            A=np.isfinite(u).astype(float);B=np.isfinite(v).astype(float)
            x=np.nan_to_num(u);y=np.nan_to_num(v)
            self.stats[k]+=np.stack([A.T@B,x.T@B,A.T@y,(x*x).T@B,A.T@(y*y),x.T@y])
    def fit(self,check):
        self.mu=self.sum/np.maximum(1,self.n)
        n,x,y,xx,yy,xy=self.stats.transpose(1,0,2,3)
        d=np.maximum(1,n)
        corr=(xy-x*y/d)/np.sqrt(np.maximum((xx-x*x/d)*(yy-y*y/d),1e-12))
        corr=np.where(n>=16,corr,0)
        self.m=np.where(corr.max(1)>.65,corr.argmax(1),-1)
        self.group=choose(self.m);self.gate=np.ones(len(self.m),bool);self.frame=None
        if not self.group.any():return
        f=Frame(embed(self.m[self.group],-1),self.m)
        if not np.isfinite(f.radius2) or f.radius2<1e-12:return
        self.frame=f
        a,X,Y=check
        def errors(M):
            idx=M[a]
            p=np.where(idx<0,self.mu,np.take_along_axis(X,idx,1))
            return (p-Y)**2
        d=errors(f.decode(np.arange(len(self.m))[:,None,None])[:,0])-errors(self.m)
        for key in np.unique(a):
            z=d[a==key]
            if np.isfinite(z).any():self.gate[key]=np.nanmean(z)>.01
    def maps(self,p):
        if self.frame is None or not self.group.any():return chain(p,self.m)
        M=decode(self.frame,self.m,p,self.gate)
        off=self.gate[p].all(2)
        if off.any():M[off]=chain(p,self.m)[off]
        return M

def inspect(M,order,mode):
    if mode=='Random':return order[:,:4]
    A=[]
    for m,o in zip(M,order):
        targets=[(j+5*(mode=='Shift'))%64 for j in m if j>=0]
        A.append(list(dict.fromkeys(targets+list(o)))[:4])
    return np.array(A)
def answer(M,A,V,bias):
    found=M[:,:,None]==A[:,None,:]
    return np.where(found.any(2),(V[:,None,:]*found).sum(2),bias[:,None])
def partial(block,r,width):
    X,p,Y=block
    def mask(v):
        if width==64:return v
        return np.where(r.random(v.shape).argsort(1).argsort(1)<width,v,np.nan)
    return p[:,0,0],mask(X),mask(Y[:,0])
def methods(S,F,p,q,src):
    ix=np.arange(len(p));g=S.maps(p)[ix,:,q]
    return np.stack([g,g,g,chain(p,S.m)[ix,:,q],F.maps(p)[ix,:,q],src[ix,:,q]],1)
