import numpy as np
from pm7.integrated.r713.unit import Unit,Fit,align,features
def joint(x,c,alt=None):
    return features(x,c,(x[:,:,None]*(c if alt is None else alt)[:,None,:]).reshape(len(x),16))
class Net:
    def __init__(self,k,i):
        q=np.linalg.qr(np.random.default_rng([715,k,i]).normal(size=(8,2)))[0]
        self.frames=[q.copy() for _ in range(4)]
        self.cross=np.zeros((4,8,8))
        self.mem=np.zeros((16,8));self.delay=np.zeros((64,8))
        self.hold=np.zeros((2,8));self.levels=[Unit(n,False) for n in (2,1)]
        self.readers=[[Fit(n,8) for n in (27,11,27,25,9,27,27)] for _ in range(2)]
    def issue(self,x):
        history=np.vstack([self.mem,x])
        prev=history[15:-1]
        mean=np.lib.stride_tricks.sliding_window_view(history,16,axis=0)[:-1].mean(2)
        self.mem=history[-16:].copy()
        top=[]
        for j,l in enumerate(self.levels):
            now=l.step(x)[1]
            top.append(np.vstack([self.hold[j],now[:-1]]))
            self.hold[j]=now[-1]
        old=np.vstack([self.delay,top[0]])
        self.delay=old[-64:].copy()
        s=np.stack([top[0],mean,top[1],prev])
        u,v,w,r=s@np.stack(self.frames)
        z=old[:-64]@self.frames[0]
        a=[joint(x,u),features(x,u),joint(x,v),features(x,prev,history[12:-4]),features(x),joint(x,w),joint(x,r)]
        stale=joint(x,u,z)
        p=np.array([[m[:121]@reader.w for m,reader in zip(a,row)]+[stale[:121]@row[0].w] for row in self.readers]).transpose(2,0,1,3)
        return s,a,stale,p,z
    def learn(self,y,offer,active):
        s,a,_,p,_=offer
        for h in range(1+int(active)):
            for m,r in zip(a,self.readers[h]):r.update(m[:121],y[:,h])
        self.cross=.95*self.cross+s[:,:121].transpose(0,2,1)@(y[:,0]-p[:,0,4])
        self.frames=[align(c@c.T,w) for c,w in zip(self.cross,self.frames)]
