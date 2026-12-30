from pathlib import Path
import numpy as np,json,runpy,math
here=Path(__file__).resolve().parent
unit=runpy.run_path(str(here.parent/'205/run.py'))['unit']
W=4096
def fit(s,u,y):
    models=[];act=0
    for h in range(1,7):
        act=act+np.roll(u,h-1)*(1<<(h-1))
        k=(s[:len(s)-h+1]<<h)+act[h-1:]
        n=np.bincount(k,minlength=36<<h);yes=np.bincount(k,weights=y[h-1:],minlength=len(n))
        li=np.zeros(len(n))
        for i in np.flatnonzero(n):
            b=yes[i];t=n[i]
            li[i]=math.lgamma(b+.5)+math.lgamma(t-b+.5)-math.lgamma(t+1)-math.log(math.pi)+t*math.log(2)
        models.append(((yes+.5)/(n+1),li.reshape(36,-1).sum(1)))
    return models
def apply(model,s,u):
    if model is None:return np.full((len(s)-6,2),.5),np.zeros(len(s)-6,bool)
    E=[np.zeros(len(s)-6)];q=[np.full((len(s)-6,2),.5)];act=0
    for h,(p,e) in enumerate(model,1):
        act=act+np.roll(u,h-1)*(1<<(h-1));z=np.roll(s,h-1)[6:];k=(z<<h)+(act[6:]&~1)
        E.append(e[z]);q.append(np.stack([p[k],p[k+1]],1))
    E=np.stack(E);peak=E.max(0);w=np.exp(E-peak);w/=w.sum(0)
    return np.einsum('ij,ijk->jk',w,np.stack(q)),peak>5
def world(seed):
    r=np.random.default_rng(seed);N=32768
    long=np.arange(N)%16384>=8192;L=np.where(long,r.integers(2,5,N),1);C=r.integers(2,size=N)*long
    J=L.cumsum()-1;I=J-L+1;S=np.full(J[-1]+1,8);S[I]=2*(L-1)+C
    S=r.permutation(36)[4*S+r.integers(4,size=len(S))]
    l=r.integers(1,5,len(S));c=r.integers(2,size=len(S));j=l.cumsum()-1;i=j-l+1
    s=np.full(j[-1]+1,8);s[i]=2*(l-1)+c;s=s*4+r.integers(4,size=len(s))
    changed=r.permutation(np.repeat([0,1],16))
    c[I[16384]:]^=changed[s[i[I[16384]:]]];s=r.permutation(36)[s]
    n=len(s);u=r.integers(2,size=n);v=c^np.bitwise_xor.reduceat(u,i);z=C^np.bitwise_xor.reduceat(v,I)
    aux=r.integers(36,size=n);aux[j]=S;Y=r.integers(2,size=n);end=j[J];Y[end]=z^(r.random(N)<.1)
    return s,u,Y,aux,i,j,I,J,v,z^u[end]^1
def run(seed):
    s,u,Y,aux,i,j,I,J,v,pref=world(seed);n=len(s);end=j[J];x=np.arange(n)
    truth=np.zeros(n,bool);truth[j]=1;eff=np.zeros((n,2),int);eff[j]=v[:,None]^u[j,None]^np.arange(2)
    bank={k:None for k in ['select','first','recent']};log=[]
    results={k:(np.full((n,2),.5),np.zeros(n,bool)) for k in bank}
    for t in range(3*W,n,W):
        candidate=fit(s[t-3*W:t-W],u[t-3*W:t-W],Y[t-3*W:t-W])
        def score(model):
            p,_=apply(model,s[t-W-6:t],u[t-W-6:t]);pr=p[np.arange(W),u[t-W:t]]
            return np.log(2*np.where(Y[t-W:t],pr,1-pr)).sum()
        new=score(candidate);old=score(bank['select']);accept=new>max(0,old)+5
        log.append(dict(t=t,new=new,old=old,accept=accept))
        if accept:
            bank['select']=candidate
            if bank['first'] is None:bank['first']=candidate
        bank['recent']=candidate
        for k,model in bank.items():
            p,m=apply(model,s[t-6:t+W],u[t-6:t+W]);results[k][0][t:t+W]=p;results[k][1][t:t+W]=m
    p,e,_=unit(s,u,Y);results['live']=(p,e>5);results['given']=(eff,truth)
    ids=np.array([8192,10240,14336,16383,24576,26624,30720,32767]);ticks=end[ids]
    out=dict(seed=seed,models={},events=ids,log=log,change=i[I[16384]],ticks=n,examples=[dict(s=s[i[I[t]]:end[t]+1],aux=aux[i[I[t]]:end[t]+1],u=u[i[I[t]]:end[t]+1],Y=Y[i[I[t]]:end[t]+1],truth=truth[i[I[t]]:end[t]+1],preferred=pref[t]) for t in ids])
    for k,(lo,mask) in results.items():
        action=(lo[x,u]>.5).astype(int);pred=np.full((n,2),.5)
        if mask.any():
            q=unit(aux[mask],action[mask],Y[mask])[0]
            pred[mask]=np.take_along_axis(q,(lo[mask]>.5).astype(int),axis=1)
        p=pred[x,u];loss=-np.log(np.where(Y,p,1-p));ok=pred[end].argmax(1)==pref
        M=dict(q=pred[ticks],updates=mask.sum(),loss=loss.mean(),lower=[lo[i[I[t]]:end[t]+1] for t in ids],emitted=[mask[i[I[t]]:end[t]+1] for t in ids])
        for tag,b in [('one',16384),('two',32768)]:
            sl=slice(I[b-2048],J[b-1]+1)
            M[tag]=dict(success=.1+.8*ok[b-2048:b].mean(),recall=mask[j[sl]].mean(),correct=(action[j[sl]]==v[sl]).mean())
        out['models'][k]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(11500,11520)],default=lambda x:x.tolist(),allow_nan=False))
