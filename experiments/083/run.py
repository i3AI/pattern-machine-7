import numpy as np,json
from pathlib import Path
def clips(rng,kind):
    n=512 if kind=='solo' else 1024
    p=rng.integers(32,size=n);a=rng.integers(1,9,size=n)
    b=rng.integers(4,size=n)*2+1+((a-1+(kind=='held'))%2)
    if kind=='new':a+=8;b+=8
    move=rng.integers(4,size=n);gap=rng.choice([4,6,8],n)
    gap=np.where((move==2)&(gap==4),rng.choice([6,8],n),gap)
    left=np.where(move==2,-1,1);right=np.where(move==3,1,-1)
    if kind=='solo':left=rng.choice([-1,1],n)
    x=np.zeros((5,n,32),int);y=x.copy()
    for j,t in enumerate(range(-2,3)):
        for pos,v,color in [(p,left,a),(p+gap,right,b)]:
            k=(pos+v*t)%32
            x[j,np.arange(n),k]=color;y[j,np.arange(n),k]+=1
            if kind=='solo':break
    assert y[:4].max()==1
    return x,y
def keys(x,w):
    z=np.zeros(x.shape[1:],np.int64)
    for a in x:
        for j in range(-w,w+1):z=z*17+np.roll(a,-j,axis=1)
    return z
class Table:
    def __init__(self,w,pairs):
        self.w=w
        k=np.concatenate([keys(x,w).ravel() for x,y in pairs])
        y=np.concatenate([y.ravel() for x,y in pairs])
        self.ids,t=np.unique(k,return_inverse=True)
        c=np.bincount(3*t+y,minlength=len(self.ids)*3).reshape(-1,3)+.5
        self.q=c/c.sum(1,keepdims=True)
    def __call__(self,x):
        k=keys(x,self.w);idx=np.minimum(len(self.ids)-1,np.searchsorted(self.ids,k))
        return np.where((self.ids[idx]==k)[:,:,None],self.q[idx],1/3)
def motion(x):
    now=x[2]>0;prev=x[1]>0
    return sum(np.roll((now&np.roll(prev,j,1)).astype(int),2*j,1) for j in [-1,1])
def run(seed):
    rng=np.random.default_rng(seed)
    solo=clips(rng,'solo');train=clips(rng,'train')
    def examples(binary):
        return [(z[i-2:i],y[i]) for a,y in [solo,train] for z in [y if binary else a] for i in [2,3]]
    x,y=train
    first=Table(1,examples(False))
    def middle(x):return np.array([first(x[i-2:i]).argmax(2) for i in [2,3]])
    second=Table(1,[(middle(x),y[4])])
    mix=Table(1,examples(False)+[(np.stack([x[2],y[3]]),y[4])])
    plain=Table(1,examples(True)+[(y[2:4],y[4])])
    direct=Table(2,[(x[:3],y[4])]);bare=Table(2,[(y[:3],y[4])])
    out=dict(seed=seed,rowsUsed=[len(t.ids) for t in [first,second,mix,plain,direct,bare]])
    for kind in ['seen','held','new']:
        x,y=clips(rng,kind);m=middle(x)
        def roll(t,a):return t(np.stack([a[2],t(a[1:3]).argmax(2)]))
        target=y[4];hit=target.max(1)==2
        assert np.array_equal(motion(x),target)
        sample=np.r_[np.flatnonzero(hit)[:2],np.flatnonzero(~hit)[:2]]
        d=dict(inputs=x[:3,sample].transpose(1,0,2).tolist(),target=target[sample].tolist(),models={},
               mid=m[:,sample].transpose(1,0,2).tolist(),stage=[first(x[i-2:i])[sample].round(5).tolist() for i in [2,3]])
        for k,q in dict(repeat=second(m),mixed=roll(mix,x),plain=roll(plain,y),direct=direct(x[:3]),bare=bare(y[:3]),physics=np.eye(3)[motion(x)]).items():
            z=q.argmax(2)
            d['models'][k]=dict(exact=(z==target).all(1).mean(),meet=(z[target==2]==2).mean(),
                 false=(z[~hit]==2).any(1).mean(),loss=-np.log2(np.take_along_axis(q,target[:,:,None],2).clip(1e-9)).mean(),outputs=q[sample].round(5).tolist())
        out[kind]=d
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1620,1640)]))
