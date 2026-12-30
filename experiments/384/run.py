from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.repeated_v1 import Layer
from pm7.phase_v1 import fit

def smooth(z):
    return np.lib.stride_tricks.sliding_window_view(z,8,axis=0).mean(-1)

def run(seed):
    rng=np.random.default_rng(seed)
    lengths=[1024,1024,1024,2048,96,2048];n=sum(lengths)
    blocks=[slice(int(t),int(t+k)) for t,k in zip(np.cumsum([0]+lengths[:-1]),lengths)]
    def curve(k):
        a=rng.normal(size=k)
        for i in range(1,k):a[i]=.97*a[i-1]+np.sqrt(1-.97**2)*a[i]
        return np.tanh(a)
    theta=np.concatenate([curve(k) for k in lengths])
    x=rng.normal(size=(n,4))
    mask=rng.integers(2,size=n)
    train=blocks[-1].start
    x[:train]*=np.sqrt(2)*(mask[:train,None]==np.arange(4)//2)
    assert np.all((x[:train]!=0).sum(1)==2) and np.all((x[train:]!=0).sum(1)==4)
    y=theta[:,None]*(x@np.linalg.qr(rng.normal(size=(4,4)))[0])+rng.normal(0,.25,(n,4))
    local=[];raw=[];details=[]
    for z in np.column_stack([x,y]).T:
        a=rng.normal(size=(8*n,4))
        w=np.linalg.qr(rng.normal(size=(4,2)))[0]
        b=(a@w[:,0]+np.repeat(z,8)*(a@w[:,1])+rng.normal(0,.05,len(a)))[:,None]
        unit=Layer((a[:8192],b[:8192]),(a[8192:16384],b[8192:16384]),rng)
        local.append(unit(a,b).reshape(n,8).mean(1))
        raw.append(unit.raw(a,b).reshape(n,8,-1).mean(1))
        details.append(np.column_stack([a,b,a@unit.w]).reshape(n,8,-1))
    z=np.column_stack(local);g=np.column_stack(raw)
    h,d=blocks[2:4]
    def top(a,b,shuffle=False):
        return Layer((a[h],b[h]),(a[d],rng.permutation(b[d]) if shuffle else b[d]),rng)
    maps=[(z[:,:4],z[:,4:]),(g[:,:16],g[:,16:]),(z[:,:4],z[:,4:]),(x,y)]
    models=[top(*p,j==2) for j,p in enumerate(maps)]
    def encode(i):
        a,b,c,k=[smooth(m(u[i],v[i])[:,None]) for m,(u,v) in zip(models,maps)]
        pairs=smooth((z[i,:4,None]*z[i,None,4:]).reshape(-1,16))
        return [a,b,smooth(z[i]),pairs,c,k,theta[i][7:,None]]
    f,t=blocks[-2:]
    practice=encode(f);test=encode(t)
    def device(i):
        m=rng.normal(size=(len(theta[i])-7,1))
        return m,m*theta[i][7:,None]+rng.normal(0,.05,m.shape)
    u,v=device(f);cmd,truth=device(t)
    out=[];corr=[]
    for a,b in zip(practice,test):
        def features(m,r):return np.column_stack([m,m*(r-a.mean(0))/np.maximum(a.std(0),1e-9)])
        out.append((features(cmd,b)@fit(features(u,a),v))[:,0])
        corr.append(np.corrcoef(theta[t][7:],b[:,0])[0,1]**2 if b.shape[1]==1 else None)
    pred=np.column_stack(out);loss=(pred-truth)**2
    def example(i):
        k=int(train+i+7)
        return dict(k=k,theta=theta[k],cmd=cmd[i,0],truth=truth[i,0],pred=pred[i],loss=loss[i],codes=[a[i] for a in test],local=z[k-7:k+1],probes=[a[k] for a in details],upper=[dict(x=a[k],pred=a[k]@m.w,target=b[k]) for m,(a,b) in zip(models,maps)])
    s=loss.mean(0)
    gates=[s[0]<=.75*s[2],s[0]<=.75*s[4],s[0]<=1.5*s[5]+.01]
    return dict(seed=seed,score=s,corr=corr,gates=gates,passes=bool(all(gates)),beats=bool(s[0]<=.85*min(s[1],s[3])),known=bool(s[5]<=.75*s[2]),examples=[example(i) for i in [0,100,500,1500,loss[:,0].argmax()]],log=np.column_stack([cmd,truth,pred]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38400,38420)],default=lambda x:x.tolist(),allow_nan=False))
