import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r704.unit import Link,back,replay,answer
def trial(k,L):
    r=np.random.default_rng([704,k,L])
    normal=lambda n:r.normal(size=(n,16))
    signs=lambda n:r.choice([-1.,1.],(n,4))
    Q=lambda:np.linalg.qr(normal(16))[0]
    noise=lambda n:np.sqrt(1-.95**2)*normal(n)
    links=[];world=[]
    def mat(i,c):
        a,b,j=world[i]
        return .95*(a*c[:,None,j])@b
    def send(m,x):
        return (x[:,None,:]@m)[:,0]+noise(len(x))
    for i in range(L):
        world.append((Q(),Q(),r.integers(0,4,16)))
        link=Link()
        for _ in range(32):
            x,c=normal(64),signs(64)
            link.learn(x,c,send(mat(i,c),x))
        links.append(link)
    def episode(n):
        x=y=normal(n)
        c=[signs(n) for _ in links]
        for i,u in enumerate(c):y=send(mat(i,u),y)
        return x,c,y,np.column_stack([np.ones(n)]+c)
    a,b,d,e=episode(2048)
    direct=Link(1+4*L)
    for t in range(0,2048,64):direct.learn(a[t:t+64],e[t:t+64],d[t:t+64])
    n=4096
    x,c,y,f=episode(n)
    g=normal(n*2).reshape(n,2,16)
    g/=np.linalg.norm(g,axis=-1,keepdims=True)
    target=(g*y[:,None]).sum(2)
    maps=[u.maps(v) for u,v in zip(links,c)]
    w=back(maps,g)
    v=replay(maps,g)
    assert np.allclose(w,v,atol=1e-12,rtol=0)
    known=back([mat(i,u) for i,u in enumerate(c)],g)
    wrong=back([np.roll(m,-1,axis=0) for m in maps],g)
    end=back([direct.maps(f)],g)
    best=lambda z:abs(z).argmax(2)
    j=best(w)
    local=np.repeat(np.linalg.norm(maps[0],axis=2).argmax(1)[:,None],2,1)
    idx=[j,local,r.integers(0,16,(n,2)),j[:,::-1],best(wrong),-np.ones_like(j),best(known),best(v),best(end),-2*np.ones_like(j)]
    p=np.stack([answer(u,l,x) for u,l in zip([w,w,w,w,w,w,known,v,end,w],idx)],-1)
    p[:,:,5]=0
    p[:,:,9]=(w*x[:,None]).sum(2)
    assert np.array_equal(idx[7],j)
    reg=abs(target[:,:,None])-np.where(p>=0,1,-1)*target[:,:,None]
    mse=(target[:,:,None]-p)**2
    cost=np.stack([reg.mean((0,1)),mse.mean((0,1))])
    def sample(t):
        return dict(t=int(t),x=x[t],c=np.stack(c)[:,t],g=g[t],target=target[t],y=y[t],ix=np.stack(idx,2)[t],p=p[t],w=w[t],known=known[t],direct=end[t])
    examples=[sample(0),sample(reg[:,0,0].argmax()),sample(np.flatnonzero(j[:,0]!=j[:,1])[0])]
    return cost,examples,(j[:,0]!=j[:,1]).mean(),np.stack([reg,mse]).reshape(2,64,-1,10).mean(2)
def run(k):
    a,b,c,d=zip(*(trial(k,L) for L in (2,6)))
    cost=np.concatenate(a)
    return dict(k=k,cost=cost,data=b,switch=c,win=cost[:,0]<cost[:,3]),np.concatenate(d)
def stats(a):
    idx=np.random.default_rng([704,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
