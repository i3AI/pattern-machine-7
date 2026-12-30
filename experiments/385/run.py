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
    from pm7.influence_v1 import selection
    actions=rng.choice([-1.,1.],n)
    theta=rng.normal(size=n);eta=rng.normal(size=n)
    for sl in blocks:
        for i in range(sl.start+1,sl.stop):
            theta[i]=.94*theta[i-1]+.25*actions[i-1]+.20*theta[i]
            eta[i]=.94*eta[i-1]+np.sqrt(1-.94**2)*eta[i]
    x=rng.normal(size=(n,4))
    mask=rng.integers(2,size=n)
    train=blocks[-1].start
    x[:train]*=np.sqrt(2)*(mask[:train,None]==np.arange(4)//2)
    assert np.all((x[:train]!=0).sum(1)==2) and np.all((x[train:]!=0).sum(1)==4)
    main=x@np.linalg.qr(rng.normal(size=(4,4)))[0]
    other=main@np.kron(np.eye(2),np.array([[0,1],[-1,0]]))
    assert np.allclose((main*other).sum(1),0)
    y=theta[:,None]*main+1.8*eta[:,None]*other+rng.normal(0,.25,(n,4))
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
    topmodel=top(z[:,:4],z[:,4:])
    g=topmodel.raw(z[:,:4],z[:,4:])
    U=selection(g[d],actions[d],rng)
    def encode(i):
        scores=smooth(g[i]@U)[1:-1]
        hist=np.lib.stride_tricks.sliding_window_view(actions[i],8)[:-2]
        assert np.array_equal(hist[-1],actions[i][-10:-2])
        return [scores[:,0:1],scores[:,1:2],scores[:,2:3],scores[:,2:],hist,theta[i][8:-1,None]]
    f,t=blocks[-2:]
    practice=encode(f);test=encode(t)
    a=actions[f][8:-1];b=actions[t][8:-1]
    truth=theta[t][9:];goal=rng.uniform(-1,1,len(b))
    opts=np.array([-1,1])
    possible=truth[:,None]+.25*(opts-b[:,None])
    assert np.allclose(possible[np.arange(len(b)),(b>0).astype(int)],truth)
    out=[];corr=[]
    for u,v in zip(practice,test):
        def design(z,action):return np.column_stack([np.ones(len(z)),(z-u.mean(0))/np.maximum(u.std(0),1e-9),action])
        w=fit(design(u,a),theta[f][9:,None])
        out.append(np.column_stack([design(v,np.full(len(v),j))@w for j in opts]))
        corr.append([np.corrcoef(v[:,0],p[t][8:-1])[0,1]**2 for p in [theta,eta]] if v.shape[1]==1 else None)
    pred=np.stack(out,1)
    choice=((pred-goal[:,None,None])**2).argmin(2)
    held=pred[np.arange(len(b))[:,None],np.arange(len(out))[None,:],(b>0).astype(int)[:,None]]
    losses=(possible-goal[:,None])**2
    actual=np.take_along_axis(losses,choice,1)
    regret=actual-losses.min(1,keepdims=True)
    score=np.stack([regret.mean(0),actual.mean(0),((held-truth[:,None])**2).mean(0)])
    def example(i):
        k=int(train+i+8)
        return dict(k=k,theta=theta[k],eta=eta[k],goal=goal[i],outcomes=possible[i],pred=pred[i],choice=opts[choice[i]],regret=regret[i],codes=[m[i] for m in test],local=z[k-7:k+1],probes=[m[k] for m in details],upper=dict(x=z[k,:4],pred=z[k,:4]@topmodel.w,target=z[k,4:]))
    s=score[0]
    gates=[s[0]<=.80*s[2],s[0]<=.80*s[1],s[0]<=1.25*s[3]+.01]
    return dict(seed=seed,score=score,corr=corr,gates=gates,passes=bool(all(gates)),beats=bool(s[0]<=.85*min(s[3:5])),examples=[example(i) for i in [0,100,500,1500,regret[:,0].argmax()]],log=np.column_stack([b,goal,possible,pred.reshape(len(b),-1)]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38500,38520)],default=lambda x:x.tolist(),allow_nan=False))
