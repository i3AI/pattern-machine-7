from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'206/run.py'));events=a['events']
W=32768
def channel(r,u):
    n=len(u);S,I,J,C=events(r,n//4)
    s,i,j,c=events(r,len(S));v=c^np.bitwise_xor.reduceat(np.pad(u,(0,len(s)-n)),i);z=C^np.bitwise_xor.reduceat(v,I)
    y=r.integers(2,size=len(s));y[j]=v^(r.random(len(S))<.1)
    aux=r.integers(36,size=len(s));aux[j]=S;Y=r.integers(2,size=len(s));end=j[J];Y[end]=z^(r.random(len(I))<.1)
    pref=np.full(len(s),-1);pref[end]=z^np.pad(u,(0,len(s)-n))[end]^1
    return (s[:n],y[:n]),aux[:n],Y[:n],pref[:n]
def run(seed):
    r=np.random.default_rng(seed);n=3*W;u=r.integers(2,size=n);ix=np.arange(n)
    lower,displays,Y,pref=zip(channel(r,u),channel(r,u));p,q=r.integers(2,size=2)
    lower=lower[::1-2*p];displays=displays[::1-2*q]
    source=ix//W%2;target=2*(p^source)+(q^source)
    Y=np.array(Y)[source,ix];pref=np.array(pref)[source,ix]
    F,emit,low=a['predict'](lower,displays,u,Y);F=F[0]
    E=a['evidence'](F,u,Y);B=E.copy();B[:,512:]-=E[:,:-512]
    choice=B.argmax(0);old=E.argmax(0)
    windows=[(j*W+i,j*W+v) for j in range(3) for i,v in [(0,4096),(W-8192,W)]]
    t=np.array([np.where(pref[i:j]>=0)[0][0]+i for i,j in windows])
    out=dict(seed=seed,events=t,target=target[t],models={},ticks=n,processed=2*emit.sum(),evidence=B[:,t].T,route=choice[t],preferred=pref[t],observed=Y[t],buttons=u[t],emitted=emit[:,t].T,low=low[:,t].transpose(1,0,2),aux=np.stack(displays,1)[t],symbols=np.stack([x for x,y in lower],1)[t],candidates=F[:,t].transpose(1,0,2))
    def recovery(v):
        x=np.r_[0,np.cumsum(v)];k=np.where(x[512:]-x[:-512]>=.95*512)[0]
        return int(k[0]+512) if len(k) else None
    out['recovery']=[recovery(v) for v in np.split(choice==target,3)]
    for k,pred in dict(recent=F[choice,ix],cumulative=F[old,ix],correct=F[target,ix],equal=F.mean(0)).items():
        prob=pred[ix,u];loss=-np.log(np.where(Y,prob,1-prob));ok=pred.argmax(1)==pref
        M=dict(q=pred[t],loss=loss.mean(),windows=[])
        for i,j in windows:
            v=slice(i,j);M['windows'].append(dict(success=.1+.8*ok[v][pref[v]>=0].mean(),loss=loss[v].mean(),recent=(choice[v]==target[v]).mean(),cumulative=(old[v]==target[v]).mean()))
        out['models'][k]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10900,10920)],default=lambda x:x.tolist(),allow_nan=False))
