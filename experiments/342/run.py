from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.feedback_v2 import receive

def simulate(drive):
    x=np.zeros((40,2))
    v=np.zeros((38,2))
    out=np.empty((len(drive),5,2))
    for t,d in enumerate(drive):
        x[0]=d
        v=.98*v+.36*(x[2:]+x[:-2]-2*x[1:-1])
        x[1:-1]+=v
        out[t]=x[[6,9,12,15,24]]
    return out

def run(seed):
    rng=np.random.default_rng(seed)
    drive=rng.normal(size=(21504,2))
    for i in range(1,len(drive)):
        rho=.965 if i<17408 else .80
        drive[i]=rho*drive[i-1]+np.sqrt(1-rho**2)*drive[i]
    if seed==34200:
        impulse=np.zeros((40,2));impulse[0,0]=1
        wave=simulate(impulse)
        for j,k in enumerate((6,9,12,15,24)):
            assert not wave[:k-1,j].any()
            assert np.isclose(wave[k-1,j,0],.36**k,rtol=1e-10,atol=0)
        assert not wave[:,:,1].any()
    z=simulate(drive)[1024:]
    state=z[:,4]
    x=(z[:,:4].reshape(-1,8)+rng.normal(0,.025,(len(z),8)))@np.linalg.qr(rng.normal(size=(8,8)))[0]
    g=np.random.default_rng([seed,342])
    n=len(x)
    angle=g.uniform(0,2*np.pi,n)
    axis=np.column_stack([np.cos(angle),np.sin(angle)])
    mode=g.integers(2,size=n)
    push=(axis*state).sum(1)
    gauge=push+g.normal(size=n)*np.where(mode,1,.05)
    meter=np.r_[np.zeros(6),push[:-6]+g.normal(0,.05,n-6)]
    prior,far,fused,w,states=receive(x,axis,mode,gauge,meter)
    if seed==34200:
        t=11264
        changed=[v[:t+128].copy() for v in (x,axis,mode,gauge,meter)]
        for j in (0,3,4):changed[j][t:]*=-1
        a,b,c,d,_=receive(*changed)
        for original,altered,limit in [(prior,a,t+1),(far,b,t+16),(fused,c,t),(w,d,t+1)]:
            assert np.allclose(original[:limit],altered[:limit])
    assert np.all((w>=0)&(w<=1)) and np.allclose(fused[2113:],(gauge[:,None]+w*(prior-gauge[:,None]))[2113:])
    pred=np.column_stack([fused,gauge,prior[:,0],far])
    periods=[];examples=[]
    def record(i):
        return dict(positions=z[i],t=i,axis=axis[i],mode=mode[i],gauge=gauge[i],target=meter[i+6],prior=prior[i],weight=w[i],pred=pred[i],
                    states=[[z[i-h] for z in states] for h in [1,16]],wrong=states[0][i-33])
    gates=[];direct=[]
    for a,b in [(8192,16384),(16384,20474)]:
        ix=np.arange(a,b)
        def stats(k):
            y=meter[k+6,None]
            return dict(zero=(y**2).mean(),variance=y.var(),error=((pred[k]-y)**2).mean(0),correct=((pred[k]>=0)==(y>=0)).mean(0),weight=w[k].mean(0),count=len(k))
        quiet=ix[mode[ix]==0];noisy=ix[mode[ix]==1]
        d=[stats(k) for k in [quiet,noisy,ix]]
        periods.append(d)
        clean,l,r=[p['error'] for p in d]
        gates.append([l[0]<=.75*l[5],l[0]<=.85*min(l[1],l[2],l[4]),clean[0]<=clean[5]+.001,r[7]<=.85*min(r[8],r[9])])
        direct.append(l[0]<=.85*l[3] and r[7]<=.85*r[10])
        error=(pred[noisy]-meter[noisy+6,None])**2
        examples.extend(record(i) for i in [quiet[0],noisy[0],noisy[error[:,0].argmax()],noisy[(error[:,5]-error[:,0]).argmax()]])
    rawpass=all(window[2]["error"][10]<=.75*window[2]["zero"] for window in periods)
    return dict(rawpass=rawpass,seed=seed,periods=periods,examples=examples,gates=gates,passes=bool(np.all(gates)),direct=bool(all(direct)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34200,34220)],default=lambda x:x.tolist(),allow_nan=False))
