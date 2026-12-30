import numpy as np
from pm7.integrated.r742.unit import centered,moments,windows
def maps(m,local):
    if not m[0,0]:return np.zeros((49,8)),0.
    a,s=centered(m)
    u=s[:32,:32];v=s[:32,32:]
    w=np.linalg.solve(u+np.eye(32),v[:,:8])
    if local:w*=0
    g=w.T@u@w;h=w.T@v
    b=np.linalg.solve(g+np.eye(8),h)
    r=s[32:,32:]-b.T@h-h.T@b+b.T@g@b
    def condition(d):
        f=np.linalg.solve(r[:d,:d]+np.eye(d),r[:d,16:])
        return f,(r[:d,16:]*f).sum()
    f,tr=condition(16)
    z=np.vstack([w@(b[:,16:]-b[:,:16]@f),f])
    return np.vstack([a[48:]-a[:48]@z,z]),(tr-condition(8)[1])/(8*m[0,0])
def inputs(mean,view):
    return np.column_stack([np.ones(251),windows(mean,np.arange(251)),mean[4:-1],view[4:-1]])
def views(x):
    return x.reshape(256,4,8).mean(1),x.reshape(256,4,8)[:,[0,3]]
class Learner:
    def __init__(self,name):
        self.name=name;self.m=np.zeros((2,2,57,57))
    def plan(self,t,goal,rand,coin):
        self.w=np.empty((2,2,49,8));gain=np.empty((2,2))
        for a,b in np.ndindex(2,2):self.w[a,b],gain[a,b]=maps(self.m[a,b],self.name=='Local')
        if t<8 or self.name=='Random':return rand.copy()
        explore=coin<.25 if self.name in ('Explore','Local') else np.zeros(256,bool)
        return np.where(explore,rand,gain[:,goal].argmax())
    def predict(self,mean,view,act):
        X=inputs(mean,view);p=np.empty((251,2,8))
        for a in range(2):
            j=act[4:-1]==a
            p[j]=np.stack([X[j]@w for w in self.w[a]],1)
        return p
    def learn(self,mean,view,act):
        h=windows(mean,np.arange(251))
        for a,b in np.ndindex(2,2):
            if self.name=='Tutor':
                self.m[a,b]+=moments(h,mean[4:-1],view[4:-1,a],view[5:,b])
            else:
                j=(act[4:-1]==a)&(act[5:]==b)
                self.m[a,b]+=moments(h[j],mean[4:-1][j],view[4:-1][j],view[5:][j])

