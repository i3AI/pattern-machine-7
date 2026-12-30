import numpy as np

def design(h):
    return np.column_stack([np.ones(len(h)),h])
def residual(s):
    w=np.linalg.solve(s[...,:9,:9]+np.eye(9),s[...,:9,9:])
    return w,s[...,9:,9:]-s[...,9:,:9]@w

class Memory:
    def __init__(self):
        self.all=np.zeros((17,17))
        self.s=np.zeros((8,18,18))
    def offer(self,h,g,policy,uniform,coin):
        z,r=residual(self.all)
        w,c=residual(self.s)
        n=self.s[:,0,0]
        v=c[:,0,0].clip(0)
        dot=g@c[:,0,1:].T
        beta=dot/(1+v)
        value=dot*beta/(1+n)
        noise=(np.trace(r)/8+.25)/(1+self.all[0,0])
        bonus=26*noise/((1+n)*(2+n))
        j=value.argmax(1)
        if policy in (0,5):j[:26]=(value[:26]+bonus).argmax(1)
        if policy==2:j[:26]=uniform[:26]
        if policy==3:j[:26]=np.where(coin[:26]<.25,uniform[:26],j[:26])
        if policy==4:j[:26]=n.argmin()
        if policy==7:j[:]=-1
        xhat=design(h)@w[:,:,0].T
        base=((design(h)@z-h)*g).sum(1)
        return j,base,xhat,beta,value,bonus
    def learn(self,h,j,seen,z):
        a=np.column_stack([design(h),z])
        self.all+=a.T@a
        if not len(j):return
        b=np.column_stack([design(h),seen,z])
        np.add.at(self.s,j,b[:,:,None]*b[:,None,:])
    def privileged(self,h,x,z):
        a=np.column_stack([design(h),z])
        self.all+=a.T@a
        b=np.concatenate([np.broadcast_to(design(h),(8,len(x),9)),x.T[:,:,None],np.broadcast_to(z,(8,len(x),8))],2)
        self.s+=b.transpose(0,2,1)@b

def measure(x,j):
    if j[0]<0:return np.zeros(len(j))
    return x[np.arange(len(j)),j]
def forecast(offer,seen):
    j,b,xhat,beta=offer[:4]
    if j[0]<0:return b
    idx=np.arange(len(j)),j
    return b+(seen-xhat[idx])*beta[idx]
