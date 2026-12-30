import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from stream import flight,panel
from pm7.common_v1 import products
from pm7.repeated_v1 import Layer,transitions
from pm7.alternatives_v1 import regress

def moving(x,n=32):
    a=np.cumsum(np.concatenate([np.zeros_like(x[:1]),x]),0)
    return (a[n:]-a[:-n])/n

def task(seed,fn):
    rng=np.random.default_rng([seed,376])
    p,q,Y=fn(np.random.default_rng(seed))
    assert len(np.unique(p,axis=0))==len(p)
    x=products(p,q);x=x[:,np.any(x[:4096],0)]
    def hidden():
        s=np.cumprod(np.where(rng.random(512)<.02,-1,1))*rng.choice([-1,1])
        return s,np.cumprod(s*np.where(rng.random(512)<.9,1,-1))*rng.choice([-1,1])
    sign,balance=np.concatenate([np.array(hidden()) for _ in range(6)],1)
    y=Y[np.arange(len(Y)),np.repeat((balance+1)//2,8)]
    lower=Layer((x[:4096],y[:4096]),(x[4096:8192],y[4096:8192]),rng)
    z=lower(x,y).reshape(-1,8).mean(1)
    raw=lower.raw(x,y).reshape(len(z),8,-1).mean(1)
    assert np.allclose(raw@lower.params[1][:,0]/lower.params[2][0],z)
    def upper(v):
        return Layer(transitions(v[1024:1536]),transitions(v[1536:2048]),rng)
    high=upper(z);oracle=upper(balance)
    def block(start):
        a=slice(start,start+512)
        l=z[a];b=balance[a];r=raw[a]
        w=np.lib.stride_tricks.sliding_window_view(l,33)
        shuffled=rng.permuted(w,axis=1)
        h=high(np.column_stack([shuffled[:,:-1].ravel(),np.ones(480*32)]),shuffled[:,1:].reshape(-1,1))
        flat=moving((r[:-1,:,None]*r[1:,None,:]).reshape(511,-1))
        codes=[moving(high(*transitions(l))),moving(l,33),moving(l[:-1]*l[1:]),h.reshape(480,32).mean(1),moving(oracle(*transitions(b))),flat,sign[a][32:]]
        cmd=rng.normal(size=(480,1))
        return [v.reshape(480,-1) for v in codes],cmd,cmd*sign[a][32:,None]+rng.normal(0,.05,(480,1))
    train,u,t=block(2048);test,v,target=block(2560)
    out=[];corr=[]
    for a,b in zip(train,test):
        def design(m,c):return np.column_stack([c,c*(m-a.mean(0))/np.maximum(a.std(0),1e-9)])
        out.append(regress(design(a,u),t,design(b,v))[:,0])
        corr.append(float(np.corrcoef(b[:,0],sign[-480:])[0,1]**2) if b.shape[1]==1 and sign[-480:].std()>0 else None)
    pred=np.stack(out,1);loss=(pred-target)**2
    def example(i):
        k=int(i+2592);j=k*8+7
        return dict(k=k,x=x[j],result=y[j],base=x[j]@lower.w,series=z[k-32:k+1],balance=balance[k-32:k+1],upper=float(np.array([z[k-1],1])@high.w[:,0]),sign=int(sign[k]),cmd=v[i,0],truth=target[i,0],pred=pred[i],loss=loss[i],codes=[a[i] for a in test])
    return dict(score=loss.mean(0),corr=corr,examples=[example(i) for i in [0,100,300,loss[:,0].argmax()]],log=np.column_stack([sign[-480:],v,target,pred]))
def run(seed):
    rows=[task(seed,flight),task(seed+100000,panel)]
    s=np.array([r['score'] for r in rows])
    gates=np.column_stack([s[:,0,None]<=.75*s[:,[1,3]],s[:,0]<=1.5*s[:,4]+.02,s[:,0]<=.85*s[:,5],s[:,0]<=.9*s[:,2],s[:,4]<=.75*s[:,1]])
    return dict(seed=seed,rows=rows,gates=gates,passes=bool(gates[:,:3].all()),flat=bool(gates[:,3].all()),product=bool(gates[:,4].all()),known=bool(gates[:,5].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37600,37620)],default=lambda x:x.tolist(),allow_nan=False))
