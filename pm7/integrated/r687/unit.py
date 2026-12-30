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

def infer(prior,a,b,y):
    x=np.where(y>0,a,1-a);z=np.where(y>0,b,1-b)
    s=np.cumsum(np.log(x/z),axis=-1)
    return 1/(1+np.exp(-s)*(1-prior)/prior)

class Net:
    def __init__(self,k):
        r=np.random.default_rng([687,k,1])
        def start():return Cell(np.tile(r.uniform(.4,.6,24),(4,1)))
        self.setting=start();self.plus=start();self.minus=start()
        self.light=Cell(np.full(2,.5));self.pairs=Cell(np.full((24,24),.5))
    def learn(self,c,b,l,h,y):
        ix=np.arange(4)
        prior=self.setting.read((ix,c))[:,None]
        a=self.plus.read((ix[:,None],b));z=self.minus.read((ix[:,None],b));z[3]=1-a[3]
        post=infer(prior,a,z,y)[:,-1]
        target=np.repeat(post[:,None],8,axis=1)
        target[1]=infer(prior[1],a[1,:,None],z[1,:,None],y[:,None])[:,0]
        post[1]=target[1].mean()
        target[2]=infer(.5,a[2],z[2],y)[-1]
        self.setting.teach((ix,c),post)
        for cell,w in [(self.plus,target),(self.minus,1-target)]:
            ind=(ix[:3,None],b)
            np.add.at(cell.mass,ind,w[:3]*(y>0))
            np.add.at(cell.n,ind,w[:3])
        self.plus.teach((3,b),np.where(y>0,target[3],1-target[3]))
        self.light.teach(h,l==y)
        self.pairs.teach((c,b),y>0)
    def test(self,c,b,l,h,y,true_c,A,D):
        p=self.setting.read((slice(None),c))
        prior=np.vstack([p,p[0],np.full(len(c),.5),true_c[c]])[:,:,None]
        def extend(cell,truth):
            m=cell.read((slice(None),b))
            return np.concatenate([m,m[:1],m[:1],truth[b][None]])
        a=extend(self.plus,A);z=extend(self.minus,D);z[3]=1-a[3]
        state=np.concatenate([prior,infer(prior,a,z,y)[:,:,:-1]],2)
        state[4]=prior[4]
        base=state*a+(1-state)*z
        r=self.light.read(h);lit=np.where(l>0,r,1-r)
        flip=self.light.read(1-h);wrong=np.where(l>0,flip,1-flip)
        mix=posterior(base,lit)
        tab=self.pairs.read((c[:,None],b))
        scores=np.stack([*mix[:6],lit,base[0],(lit+base[0])/2,posterior(base[0],wrong),posterior(tab,lit),mix[6]])
        return scores,state,a,z,tab,wrong

