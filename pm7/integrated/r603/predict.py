import numpy as np
class Unit:
    def __init__(self,n):
        self.G=np.eye(n);self.H=np.zeros((n,n));self.n=0
    def learn(self,x,y):
        self.G+=x.T@x;self.H+=x.T@y;self.n+=len(x)
    def weights(self):
        return np.linalg.solve(self.G,self.H)
def stream(z,tag):
    bank=[Unit(8)];upper=Unit(5);pool=Unit(8);recent=Unit(8);known=[Unit(8) for _ in range(3)]
    prev=np.zeros(8,int)
    for t,keys in enumerate(tag):
        obs=z[12*t:12*t+13].transpose(1,0,2)
        x=obs[:,:-1];y=obs[:,1:]
        W=np.array([u.weights() for u in bank])
        prior=upper.weights()[prev,:len(bank)]
        a=prior.argmax(1);c=upper.H[prev,:len(bank)].argmax(1)
        base=[a,prev,np.roll(a,-1),prev,c]
        extra=[np.stack([known[i].weights() for i in keys]),np.broadcast_to(pool.weights(),(8,8,8)),np.broadcast_to(recent.weights(),(8,8,8)),np.broadcast_to(np.eye(8),(8,8,8))]
        def issue(ids,start,h):
            maps=np.stack([W[i] for i in ids]+extra)
            p=obs[None,:,start,None,:]
            for _ in range(h):p=p@maps
            return p[:,:,0]
        early=[issue(base,0,h) for h in (1,4)]
        errors=((x[None]@W[:,None]-y[None])**2).mean(-1)
        heard=errors[:,:,:4].mean(2).argmin(0)
        after=issue([heard,prev,base[2],heard,heard],4,1)
        loss=errors.mean(2);ids=loss.argmin(0)
        bad=loss.min(0)>np.mean(y*y,(1,2))
        if bad.any() and min(u.n for u in bank)>=96 and len(bank)<5:
            ids[bad]=len(bank);bank.append(Unit(8))
        yield np.stack(early+[after]),np.stack([prev,a,heard,ids]),prior,len(W)
        if t:upper.learn(np.eye(5)[prev],np.eye(5)[ids])
        recent=Unit(8)
        for b,m in [(bank,ids),(known,keys),([pool],keys*0),([recent],keys*0)]:
            for i,u in enumerate(b):u.learn(x[m==i].reshape(-1,8),y[m==i].reshape(-1,8))
        prev=ids
