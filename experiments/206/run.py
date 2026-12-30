from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def unit(s,u,y):
    n=len(s);prob=np.full((n,7,2),.5);E=np.full((n,7),-np.inf);E[:,0]=0
    actions=np.zeros(n,int);ix=np.arange(n)
    for h in range(1,7):
        actions+=np.roll(u,h-1)*(1<<(h-1))
        z=np.roll(s,h-1);key=(z<<h)+(actions&~1);valid=ix>=h-1
        for b in [0,1]:
            hits=valid&(u==b)
            order=np.argsort(key,kind='stable');k=key[order];new=np.r_[True,k[1:]!=k[:-1]]
            first=np.maximum.accumulate(np.where(new,ix,0))
            def prior(v):
                totals=np.r_[0,np.cumsum(v[order])[:-1]]
                return totals-totals[first]
            prob[order,h,b]=(prior(hits*y)+.5)/(prior(hits)+1)
        p=prob[ix,h,u];g=np.where(valid,np.log(2*np.where(y,p,1-p)),0)
        order=np.argsort(z,kind='stable');k=z[order];new=np.r_[True,k[1:]!=k[:-1]]
        # Each symbol accumulates from zero. Never subtract the cumulative
        # sum of other symbols, which can change rounded ties on prefixes.
        for group in np.split(order,np.flatnonzero(new)[1:]):
            E[group,h]=np.r_[0,np.cumsum(g[group][:-1])]
        E[~valid,h]=-np.inf
    w=np.exp(E-E.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    return np.einsum('ij,ijk->ik',w,prob),E.max(1),E.argmax(1)
def events(r,N):
    L=r.integers(1,5,N);c=r.integers(2,size=N);end=L.cumsum()-1;start=end-L+1
    s=np.full(end[-1]+1,8);s[start]=2*(L-1)+c
    return r.permutation(36)[s*4+r.integers(4,size=len(s))],start,end,c
def world(seed):
    r=np.random.default_rng(seed);N=8192
    S,I,J,C=events(r,N);s,i,j,c=events(r,len(S));n=len(s);u=r.integers(2,size=n)
    v=c^np.bitwise_xor.reduceat(u,i);z=C^np.bitwise_xor.reduceat(v,I)
    y=r.integers(2,size=n);y[j]=v^(r.random(len(S))<.1)
    aux=r.integers(36,size=n);aux[j]=S;Y=r.integers(2,size=n);end=j[J];Y[end]=z^(r.random(N)<.1)
    S2,I2,J2,C2=events(r,n//2+1)
    s2,i2,j2,c2=events(r,len(S2))
    if len(s2)<n:raise ValueError('short')
    j2=j2[j2<n];v2=c2[:len(j2)]^np.bitwise_xor.reduceat(u[:j2[-1]+1],i2[:len(j2)])
    y2=r.integers(2,size=n);y2[j2]=v2^(r.random(len(j2))<.1)
    aux2=r.integers(36,size=n);aux2[j2]=S2[:len(j2)]
    p,q=r.integers(2,size=2);lower=[(s,y),(s2[:n],y2)][::1-2*p];displays=[aux,aux2][::1-2*q]
    return lower,displays,u,Y,end,z^u[end]^1,i[I],2*p+q
def predict(lower,displays,u,Y):
    n=len(u);idx=np.arange(n);F=np.full((2,4,n,2),.5);events=[];forecasts=[]
    for h,(s,y) in enumerate(lower):
        low,ev,lag=unit(s,u,y);emit=ev>5;guess=(low>.5).astype(int)
        events.append(emit);forecasts.append(low)
        for j,x in enumerate(displays):
            for k,act in enumerate([guess[idx,u],y]):
                pred,_,_=unit(x[emit],act[emit],Y[emit])
                F[k,h*2+j,emit]=np.take_along_axis(pred,guess[emit],axis=1)
    return F,np.array(events),np.array(forecasts)
def evidence(F,u,Y):
    p=F[:,np.arange(len(u)),u];ll=np.log(2*np.where(Y,p,1-p))
    return np.c_[np.zeros(4),np.cumsum(ll[:,:-1],axis=1)]
def run(seed):
    lower,displays,u,Y,end,pref,start,target=world(seed);F,emit,low=predict(lower,displays,u,Y)
    E,N=[evidence(f,u,Y) for f in F];ix=np.arange(len(u));choice=E.argmax(0)
    wrong=np.where(choice!=target)[0];ids=np.r_[0,10,100,500,1000,2047,4095,6143,8190,8191];t=end[ids]
    out=dict(seed=seed,events=ids,target=target,models={},ticks=len(u),processed=2*emit.sum(),stable=int(wrong[-1]+1) if len(wrong) else 0,
             evidence=E[:,t].T,route=choice[t],preferred=pref[ids],observed=Y[t],buttons=u[t],emitted=emit[:,t].T,low=low[:,t].transpose(1,0,2),aux=np.stack(displays,1)[t],symbols=np.stack([x for x,y in lower],1)[t],candidates=F[0][:,t].transpose(1,0,2))
    for k,pred in dict(select=F[0,choice,ix],fixed=F[0,0],correct=F[0,target],equal=F[0].mean(0),feedback=F[1,N.argmax(0),ix]).items():
        p=pred[ix,u];loss=-np.log(np.where(Y,p,1-p));ok=pred[end].argmax(1)==pref
        M=dict(q=pred[t],loss=loss.mean())
        for tag,a,b in [('early',0,2048),('late',6144,8192)]:
            v=slice(start[a],end[b-1]+1)
            out[tag]=(choice[v]==target).mean()
            M[tag]=dict(success=.1+.8*ok[a:b].mean(),loss=loss[v].mean())
        out['models'][k]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10800,10820)],default=lambda x:x.tolist(),allow_nan=False))
