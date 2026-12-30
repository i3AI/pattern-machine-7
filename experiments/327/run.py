import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.predictive_v1 import State
def run(seed):
    g=np.random.default_rng(seed)
    n=7168
    def frame(d):return np.linalg.qr(g.normal(size=(d,d)))[0]
    A=frame(12)
    rotated=A.copy()
    rotated[4:]=frame(8)@A[4:]
    assert np.allclose(rotated@rotated.T,np.eye(12))
    latent=g.normal(size=(n,12))
    rho=np.array([.85,-.75])
    for t in range(1,n):
        latent[t,:2]=rho*latent[t-1,:2]+np.sqrt(1-rho**2)*latent[t,:2]
    signs=g.choice([-1,1],size=(n,2))
    latent[:,2:4]=.12*signs
    latent[:,4:]*=np.linspace(.4,1.1,8)
    x=latent@A
    x[5120:6144]=latent[5120:6144]@rotated
    a=g.choice([-1,1],size=n)
    lag=g.permutation([5,13])
    gauges=g.choice([-1,1],size=(n,2))
    for j,h in enumerate(lag):
        gauges[h:,j]=a[:-h]*signs[:-h,j]
    gauges=gauges+g.normal(0,.1,size=gauges.shape)
    s=State(12,2,16)
    for t in range(4096):s.observe(x[t],a[t],gauges[t])
    u=x[:4080]
    assert np.allclose(s.C,np.eye(12)+u.T@u)
    for h in range(16):
        v=slice(h+1,4081+h)
        assert np.allclose(s.B[:,14*h:14*h+14],u.T@np.c_[x[v],a[:4080,None]*gauges[v]])
    q=s.frames(frame(12))
    targets=[m[:,:r] for r in (2,4) for m in q]+[np.eye(12)]
    fits=[s.decoder(m) for m in targets]
    delay=[np.square((u@m@f).reshape(-1,16,14)[:,:,12:]).mean(0).argmax(0)+1 for m,f in zip(targets,fits)]
    goal=g.normal(size=(n,2))
    goal/=np.linalg.norm(goal,axis=1,keepdims=True)
    windows=[];examples=[]
    for start in [4096,5120,6144]:
        ids=np.arange(start,start+1023)
        data=x[ids]
        actual=x[ids+1]
        score=(goal[ids]*signs[ids]).sum(1)
        stats=[];pairs=[]
        for m,f in zip(targets,fits):
            z=data@m
            y=(z@f).reshape(-1,16,14)
            effect=y[:,:,12:].sum(1)
            action=np.where((goal[ids]*effect).sum(1)>=0,1,-1)
            regret=np.abs(score)-action*score
            mse=np.mean((y[:,0,:12]-actual)**2)
            # The same observed one-step targets imply the best restricted next-message fit.
            simple=y[:,0,:12]@m
            rich=data@fits[-1][:,:12]@m
            truth=actual@m
            den=(truth**2).sum()
            closure=(((simple-truth)**2).sum()-((rich-truth)**2).sum())/den
            stats.append([regret.mean(),mse,closure])
            pairs.append((z,effect,action,regret,y[:,0,:12],simple,rich,truth))
        windows.append(stats)
        for j in [0,pairs[5][3].argmax(),(pairs[6][3]-pairs[5][3]).argmax()]:
            i=ids[j]
            examples.append(dict(t=i,x=x[i],actual=actual[j],goal=goal[i],sign=signs[i],pairs=[[v[j] for v in pair] for pair in pairs]))
    windows=np.array(windows)
    r,m,c=windows.transpose(2,0,1)
    gates=[(r[:,5]<=r[:,-1]+.05).all(),(r[:,5]<=.5*r[:,[6,8,9]].min(1)).all(),(m[:,5]<=1.05*m[:,-1]).all(),(c[:,5]<=.03).all(),np.array_equal(delay[5],lag)]
    return dict(seed=seed,lag=lag,delay=delay,windows=windows,examples=examples,gates=gates,passes=all(gates),whiten=bool(r[:,5].mean()+.05<=r[:,7].mean()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(32700,32720)],default=lambda x:x.tolist(),allow_nan=False))
