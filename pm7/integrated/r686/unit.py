import numpy as np

def posterior(prior,like):
    a=prior*like
    return a/(a+(1-prior)*(1-like))

def belief(initial,match,y):
    likelihood=np.where(y>0,match,1-match)
    odds=np.log(likelihood/(1-likelihood)).cumsum(axis=-1)
    return 1/(1+np.exp(-odds)*(1-initial)/initial)

class Cell:
    def __init__(self,p):
        self.mass=2*p.copy()
        self.n=np.full(p.shape,2.)
    def read(self,idx):
        return self.mass[idx]/self.n[idx]
    def teach(self,idx,p):
        np.add.at(self.mass,idx,p)
        np.add.at(self.n,idx,1.)

class Net:
    def __init__(self,k):
        r=np.random.default_rng([686,k,1])
        def start():return Cell(np.tile(r.uniform(.4,.6,24),(3,1)))
        self.setting=start();self.button=start()
        self.light=Cell(np.full(2,.5));self.pairs=Cell(np.full((24,24),.5))
    def learn(self,c,b,l,h,y):
        ix=np.arange(3)
        prior=self.setting.read((ix,c))[:,None]
        m=self.button.read((ix[:,None],b))
        post=belief(prior,m,y)[:,-1:]
        target=np.repeat(post,8,axis=1)
        target[1]=posterior(prior[1],np.where(y>0,m[1],1-m[1]))
        upper=target.mean(1)
        upper[2]=belief(prior[2],m[2],np.roll(y,1))[-1]
        self.setting.teach((ix,c),upper)
        self.button.teach((ix[:,None],b),np.where(y>0,target,1-target))
        self.light.teach(h,l==y)
        self.pairs.teach((c,b),y>0)
    def test(self,c,b,l,h,y,true_c,true_b):
        # Each row is a complete group. The one-step shift excludes the current answer.
        p=self.setting.read((slice(None),c))
        m=self.button.read((slice(None),b))
        prior=np.vstack([p,p[0],np.full(len(c),.5),true_c[c]])[:,:,None]
        match=np.concatenate([m,m[:1],m[:1],true_b[b][None]])
        state=np.concatenate([prior,belief(prior,match,y)[:,:,:-1]],2)
        state[[1,3]]=prior[[1,3]]
        base=state*match+(1-state)*(1-match)
        r=self.light.read(h);lit=np.where(l>0,r,1-r)
        flip=self.light.read(1-h);wrong=np.where(l>0,flip,1-flip)
        mix=posterior(base,lit)
        tab=self.pairs.read((c[:,None],b))
        scores=np.stack([*mix[:5],lit,base[0],(lit+base[0])/2,posterior(base[0],wrong),posterior(tab,lit),mix[5]])
        return scores,state,match,tab,wrong

