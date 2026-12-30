import numpy as np,json
from pathlib import Path
def stream(rng,n,T,world):
    x=rng.choice([-1.,1.],(n,n));out=[]
    for t in range(T+16):
        if t>=16:out.append(x)
        z=sum(np.roll(x,i,j) for i in [-1,1] for j in [0,1])
        x=np.sign(x+(1 if world=='agree' else -1)*z)*np.where(rng.random(x.shape)<.08,-1,1)
        if world=='null':x=rng.choice([-1.,1.],x.shape)
    return np.array(out)
def blocks(x,n):
    T,H,W=x.shape
    return x.reshape(T,H//n,n,W//n,n).transpose(0,1,3,2,4).reshape(T,H//n,W//n,n*n)
def direction(x,l):
    z=x.reshape(len(x),-1,x.shape[-1])
    a=z[:len(z)-l].reshape(-1,z.shape[-1]);b=z[l:].reshape(a.shape)
    c=a.T@b
    v=np.linalg.eigh(c+c.T)[1][:,-1]
    return v*np.sign(v[np.argmax(abs(v))])
def hierarchy(x,j,k):
    v=direction(blocks(x[:64],2),j)
    u=direction(blocks(blocks(x[64:128],2)@v,2),k)
    return v,u,np.kron(u.reshape(2,2),v.reshape(2,2)).ravel()
def fit(x,y,z):
    a=x.mean(0);b=y.mean(0)
    w=np.linalg.solve((x-a).T@(x-a)+np.eye(len(a)),(x-a).T@(y-b))
    return (z-a)@w+b
def run(seed,world):
    rng=np.random.default_rng(seed)
    x=stream(rng,32,192,world);y=stream(rng,48,64,world)
    v,u,r=hierarchy(x,2,4)
    assert np.allclose(blocks(x,4)@r,blocks(blocks(x,2)@v,2)@u)
    weights=dict(repeat=r,direct=direction(blocks(x[:128],4),4),instant=hierarchy(x,0,0)[2],
                 average=np.ones(16)/4,corner=np.eye(16)[0],raw=np.eye(16))
    def data(z):
        h=blocks(z,4)
        return h[:-4].reshape(-1,16),h[4:].reshape(-1,16)
    a,b=data(x[128:]);c,d=data(y)
    scale=np.sqrt(np.mean((b@r)**2))
    models={}
    for name,w in weights.items():
        h=(a@w).reshape(len(a),-1);z=(c@w).reshape(len(c),-1)
        q=np.clip(fit(h,b,z),-1,1)
        s=fit(h,(b@r)/scale,z)
        models[name]=dict(skill=1-((q-d)**2).mean(),accuracy=((q>=0)==(d>0)).mean(),
            closure=((s-d@r/scale)**2).mean(),weights=w.tolist() if name!='raw' else [],
            outputs=q[:144].round(4).tolist())
    return dict(first=v.tolist(),second=u.tolist(),models=models,inputs=c[:144].astype(int).tolist(),targets=d[:144].astype(int).tolist())
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,**{w:run(i,w) for w in ['agree','oppose','null']}) for i in range(1580,1600)]))
