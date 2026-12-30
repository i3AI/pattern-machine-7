from pathlib import Path
import numpy as np,json,runpy,math
here=Path(__file__).resolve().parent
unit=runpy.run_path(str(here.parent/'205/run.py'))['unit']
W=4096
def fit(s,u,y,mask):
    models=[];act=0
    for h in range(1,7):
        act=act+np.roll(u,h-1)*(1<<(h-1))
        k=(s[:len(s)-h+1]<<h)+act[h-1:]
        keep=mask[h-1:];k=k[keep];n=np.bincount(k,minlength=36<<h);yes=np.bincount(k,weights=y[h-1:][keep],minlength=len(n))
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
def events(r,N,expose=False):
    L=r.integers(1,5,N);c=r.integers(2,size=N);end=L.cumsum()-1;start=end-L+1
    if expose:c[L==1]=0
    s=np.full(end[-1]+1,8);s[start]=2*(L-1)+c
    perm=r.permutation(36)
    return perm[s*4+r.integers(4,size=len(s))],start,end,c,perm[:4]
def run(seed):
    r=np.random.default_rng(seed);N=32768
    S,I,J,C,known=events(r,N,True);s,i,j,c,_=events(r,len(S));n=len(s);u=r.integers(2,size=n)
    v=c^np.bitwise_xor.reduceat(u,i);z=C^np.bitwise_xor.reduceat(v,I)
    y=r.integers(2,size=n);y[j]=v^(r.random(len(S))<.1)
    aux=r.integers(36,size=n);aux[j]=S;Y=r.integers(2,size=n);end=j[J];Y[end]=z^(r.random(N)<.1)
    h=32768;t=98304
    model=fit(s[:h],u[:h],Y[:h],np.ones(h,bool))
    val=np.arange(h,2*h);score=np.zeros(len(val));bits=0
    for lag,(p,e) in enumerate(model):
        bits+=u[val-lag]<<lag
        score+=p[(s[val-lag]<<(lag+1))+bits]-.5
    gain=np.bincount(aux[val],weights=score*(2*Y[val]-1),minlength=36)/np.sqrt(np.maximum(1e-12,np.bincount(aux[val],weights=score**2,minlength=36)))
    def profile(b):
        parts=[]
        for lag in range(1,7):
            idx=np.arange(b*h+lag-1,(b+1)*h);act=sum(u[idx-k]<<k for k in range(lag))
            k=(s[idx-lag+1]<<lag)+act
            A=np.zeros((36,36<<lag));np.add.at(A,(aux[idx],k),2*Y[idx]-1)
            parts.append(A*2**(lag/2))
        return np.hstack(parts)/np.sqrt(np.maximum(1,np.bincount(aux[b*h:(b+1)*h],minlength=36)))[:,None]
    G=profile(0)@profile(1).T;vec=np.linalg.eigh((G+G.T)/2)[1][:,-1]
    if vec.sum()<0:vec=-vec
    def select(v):
        order=np.argsort(-v);scores=[0.];sizes=[0,1,2,4,8,16,32,36]
        for size in sizes[1:]:
            sel=np.isin(aux[:t],order[:size]);fit0=fit(s[:2*h],u[:2*h],Y[:2*h],sel[:2*h])
            q,_=apply(fit0,s[2*h-6:t],u[2*h-6:t]);pr=q[np.arange(h),u[2*h:t]]
            scores.append(np.log(2*np.where(Y[2*h:t],pr,1-pr))[sel[2*h:]].sum())
        return order[:sizes[np.argmax(scores)]],order[:4],scores
    keep,four,ev=select(vec);rank,rank4,rv=select(gain)
    actual=np.zeros(n,bool);actual[j]=1;effective=np.zeros((n,2));effective[j]=v[:,None]^u[j,None]^np.arange(2)
    ids=np.where(J>I)[0][-4096:];pref=z^u[end]^1;ex=ids[-8:];ix=np.arange(t,n)
    assert i[I[ids[0]]]>t
    out=dict(seed=seed,models={},known=known,keep=keep,rank=rank,rank4=rank4,four=four,ev=ev,rv=rv,vec=vec,gain=gain,events=ex,precision=np.isin(keep,known).sum()/max(1,len(keep)),recall=np.isin(known,keep).mean(),examples=[dict(s=s[i[I[b]]:end[b]+1],aux=aux[i[I[b]]:end[b]+1],u=u[i[I[b]]:end[b]+1],Y=Y[i[I[b]]:end[b]+1],truth=actual[i[I[b]]:end[b]+1],preferred=pref[b]) for b in ex])
    for name,chosen in dict(spectral=keep,rank=rank,four=four,rank4=rank4,known=known,all=np.arange(36)).items():
        if chosen is not None:
            m=fit(s[:t],u[:t],Y[:t],np.isin(aux[:t],chosen))
            lo,mask=apply(m,np.r_[np.zeros(6,int),s[t:]],np.r_[np.zeros(6,int),u[t:]])
            mask[:5]=False
        elif name=='flat':lo=np.tile(np.arange(2),(len(ix),1));mask=np.ones(len(ix),bool)
        else:lo=effective[t:];mask=actual[t:]
        action=(lo[np.arange(len(ix)),u[t:]]>.5).astype(int);pred=np.full_like(lo,.5,dtype=float)
        if mask.any():
            q=unit(aux[t:][mask],action[mask],Y[t:][mask])[0]
            pred[mask]=np.take_along_axis(q,(lo[mask]>.5).astype(int),axis=1)
        ev=j[np.concatenate([np.arange(I[b],J[b]+1) for b in ids])]-t
        out['models'][name]=dict(size=len(chosen),coverage=np.isin(known,chosen).mean(),success=.1+.8*(pred[end[ids]-t].argmax(1)==pref[ids]).mean(),updates=mask.sum(),recall=mask[ev].mean(),correct=(action[ev]==effective[t+ev,u[t+ev]]).mean(),q=pred[end[ex]-t],lower=[lo[i[I[b]]-t:end[b]+1-t] for b in ex],emitted=[mask[i[I[b]]-t:end[b]+1-t] for b in ex])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(11700,11720)],default=lambda x:x.tolist(),allow_nan=False))
