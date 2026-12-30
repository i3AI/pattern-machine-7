from pm7.integrated.r701.unit import *
class Router:
    def __init__(self):
        self.means=[];self.n=[];self.diff=[];self.old=None
    def observe(self,z):
        dist=[np.sum((u-z)**2) for u in self.means]
        if not dist or (len(dist)<4 and len(self.diff)>=3 and min(dist)>4*max(1e-10,np.median(self.diff))):
            j=len(dist)
            self.means.append(z.copy());self.n.append(1)
        else:
            j=int(np.argmin(dist));self.n[j]+=1
            self.means[j]+=(z-self.means[j])/self.n[j]
        if self.old is not None:self.diff=(self.diff+[np.sum((self.old-z)**2)])[-16:]
        self.old=z
        return j
def predict(net,keys):
    if net is None:return np.full((448,2,16),1/16)
    p=net.total/net.total[0].sum()
    for j in range(6):
        v=net.s[j,keys[:,j]]
        u=v[:,0].sum(1)
        b=np.floor(np.log2(np.maximum(1,u))).astype(int).clip(0,12)
        a=(net.g[j,b]/net.d[j,b]).clip(0,1)[:,:,None]
        p=p+a*(v/np.maximum(1,u[:,None,None])-p)*(u[:,None,None]>0)
    return p
class System:
    def __init__(self,k):
        self.pool=Net()
        self.routers=[Router(),Router()]
        self.banks=[[None]*4 for _ in range(8)]
        self.read=[0]*8
        self.rng=np.random.default_rng([702,k])
    def step(self,x,i,t):
        if t%7==0:self.banks[6][0]=None
        self.read[7]=i
        history=self.pool.hist
        h=[history]+[b[-32:] for b in x[:-1]]
        keys=np.concatenate([encode(a,b) for a,b in zip(h,x)])
        y=np.concatenate([targets(b) for b in x])
        winner=[predict(net,keys) for net in self.banks[4]]
        p=[predict(bank[j],keys) if l!=4 else winner[j] for l,(bank,j) in enumerate(zip(self.banks,self.read))]
        pooled=np.concatenate([self.pool.step(b)[0] for b in x])
        p[5]=pooled[:,:,0]
        z=x[:,:112].ravel()
        raw=np.bincount(z,minlength=16)/448
        e=np.zeros((16,16))
        np.add.at(e,z,y[:,0]-pooled[:,0,1])
        err=self.routers[0].observe(e/448)
        choice=int(np.argmin([np.mean((v-y)**2) for v in winner]))
        write=[err,self.routers[1].observe(raw),int(self.rng.integers(4)),self.read[0],choice,0,0,i]
        for l,j in enumerate(write):
            if l==5:continue
            if self.banks[l][j] is None:self.banks[l][j]=Net()
            net=self.banks[l][j]
            net.hist=history
            for b in x:net.step(b)
        trace=[self.read.copy(),write.copy()]
        self.read=write.copy();self.read[3]=err
        return np.stack(p,2),y,trace
