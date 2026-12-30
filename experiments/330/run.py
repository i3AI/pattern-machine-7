import numpy as np,json,sys,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.factors_v1 import Factors
from pm7.reader_v1 import Reader,products
signs=runpy.run_path(str(here.parent/'329/run.py'))['generate']
def phase(seed):
    rng=np.random.default_rng(seed)
    n=16384
    def frame():return np.linalg.qr(rng.normal(size=(8,8)))[0]
    angle=rng.uniform(0,2*np.pi,(2,n))
    signs=np.stack((np.cos(angle),np.sin(angle)),2)
    latent=rng.normal(size=(2,n,8))
    rho=np.array([.85,-.75])
    for t in range(1,n):
        latent[:,t,:2]=rho*latent[:,t-1,:2]+np.sqrt(1-rho**2)*latent[:,t,:2]
    latent[:,:,2:4]=.12*signs
    latent[:,:,4:]*=np.linspace(.4,1.1,4)
    x=latent@np.stack([frame(),frame()])
    total=angle.sum(0)
    effects=np.stack((np.cos(total),np.sin(total)),1)
    assert np.allclose(effects[:,0],signs[0,:,0]*signs[1,:,0]-signs[0,:,1]*signs[1,:,1]) and np.allclose(effects[:,1],signs[0,:,1]*signs[1,:,0]+signs[0,:,0]*signs[1,:,1])
    a=rng.choice([-1,1],n)
    lag=rng.permutation([5,13])
    g=rng.choice([-1,1],size=(n,2)).astype(float)
    for j,h in enumerate(lag):g[h:,j]=a[:-h]*effects[:-h,j]
    g+=rng.normal(0,.1,g.shape)
    random=np.stack([frame()[:,:4],frame()[:,:4]])
    G=rng.normal(size=(n,2))
    return x,a,g,random,effects,lag,G/np.linalg.norm(G,axis=1,keepdims=True)

def process(x,a,g,seed,check=False):
    rng=np.random.default_rng([seed,330])
    Q=np.linalg.qr(rng.normal(size=(2,8,6)))[0]
    nets=[Factors(Q,m) for m in ['adaptive','frozen','detached']]
    joint=Reader(64)
    W=np.tile(np.eye(8),(2,1,1))
    C=W.copy();B=np.zeros_like(C)
    sensory=[];forecast=[];messages=[]
    for t in range(0,len(a),64):
        if t:
            prev=x[:,t-64:t]
            W+=prev.transpose(0,2,1)@prev
            e,v=np.linalg.eigh(W/t)
            whiten=(v/np.sqrt(e[:,None,:]))@v.transpose(0,2,1)
        else:whiten=W.copy()
        if t>=128:
            ix=np.arange(t-80,t-16)
            assert ix[-1]+16<t
            z=x[:,ix]
            goal=(a[ix,None,None]*g[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
            for net in nets:net.step(z@whiten,x[:,ix+1],goal)
            C+=z.transpose(0,2,1)@z
            B+=z.transpose(0,2,1)@x[:,ix+1]
            joint.observe(products(z),goal)
        raw=x[:,t:t+64]
        results=[net.read(raw@whiten) for net in nets]
        q=joint.whiten()
        f=q@joint.fit(q)
        if check and t==1024:
            ix=np.arange(48,t-16)
            r=products(x[:,ix])@q
            y=(a[ix,None,None]*g[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
            assert np.allclose(f,q@np.linalg.solve(np.eye(64)+r.T@r,r.T@y))
        results.append((raw,raw@np.linalg.solve(C,B),products(raw)@f))
        messages.append([u[0] for u in results])
        sensory.append(np.stack([u[1] for u in results]))
        forecast.append(np.stack([u[2] for u in results]))
    assert np.array_equal(nets[1].p[0],Q)
    return np.concatenate(sensory,2),np.concatenate(forecast,1).reshape(4,len(a),16,2),messages

def run(seed,kind):
    x,a,g,_,effects,lag,G=(phase if kind else signs)(seed)
    s,y,m=process(x,a,g,seed,seed%100==0)
    if seed%100==0:
        X=x[:,:1152].copy();Y=g[:1152].copy()
        X[:,1024:]*=-1;Y[1024:]*=-1
        u,v,_=process(X,a[:1152],Y,seed)
        assert np.array_equal(u[:,:,:1024],s[:,:,:1024]) and np.array_equal(v[:,:1024],y[:,:1024])
    pred=y.sum(2)
    pick=np.where((G*pred).sum(2)>=0,1,-1)
    score=(G*effects).sum(1)
    loss=abs(score)-score*pick
    windows=[];examples=[]
    def sample(i):
        return dict(t=i,x=x[:,i],goal=G[i],truth=effects[i],actual=x[:,i+1],msg=[p[:,i%64] for p in m[i//64]],near=s[:,:,i],pred=pred[:,i],pick=pick[:,i],loss=loss[:,i])
    for j in range(4):
        start=j*4096
        ix=np.arange(start,start+4095)
        error=((s[:,:,ix]-x[:,ix+1])**2).mean((1,2,3))
        r=loss[:,start:start+4096].mean(1)
        windows.append([r,error])
        for k in [0,loss[0,ix].argmax(),(loss[1,ix]-loss[0,ix]).argmax()]:
            examples.append(sample(start+k))
    delays=(y[:,-4096:]**2).mean(1).argmax(1)+1
    gates=np.stack([r<=.12,r<=r[3]+.05,r<=.5*r[1],(delays==lag).all(1),error<=1.1*error[3]],1)
    return dict(windows=windows,examples=examples,lag=lag,delays=delays,gates=gates,passes=gates.all(1))
if __name__=='__main__':
    rows=[dict(seed=i,signs=run(i,0),phase=run(i+100000,1)) for i in range(33000,33020)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
