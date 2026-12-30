from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'177/run.py'))
group=a['group']
def build(X,u,goal,pay):
    train=X[-4097:];actions=u[-4096:];stats=[]
    for b in range(2):
        x=X[:-1][u==b];y=X[1:][u==b];h=np.c_[x,np.ones(len(x))];stats.append((h.T@h,h.T@y))
    g,enc=a['encode'](train,a['fit'](stats));n=g.max()+1
    H=np.eye(n)[g];centers=(H.T@train)/H.sum(0)[:,None]
    counts=np.zeros((n,2,n));np.add.at(counts,(g[:-1],actions,g[1:]),1)
    q=np.zeros((n,2,8));np.add.at(q,(g[:-1],actions),pay[-4096:])
    q=q/np.maximum(1,counts.sum(2,keepdims=True));c=counts.copy();m=np.arange(n);values=[]
    for i in range(6):
        values.append(q[m]);v=q.max(1)
        j=group(a['a']['a']['prob'](c).reshape(len(c),-1),len(c))[0];m=j[m]
        agg=a['a']['a']['pool'](c,j);q=a['a']['a']['prob'](agg)@v;c=a['a']['a']['compress'](agg,j)
    sig=(train[:,:4]>0)@(2**np.arange(4));table=np.full((n,16),.01);np.add.at(table,(g,sig),1)
    return centers,np.array(values),.99*a['a']['a']['prob'](counts)+.01/n,table,g,sig
def run(seed):
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(64,80));B=S.copy();B[:,4:]=r.choice([-1.,1.],size=(64,76))
    u=r.integers(2,size=8192+5632);z=[r.integers(64)]
    for b,e in zip(u,r.random(len(u))<.2):
        j=z[-1];z.append((2*j)%64+(j%2^int(b)^int(e)))
    z=np.array(z);true=np.zeros((64,2,64))
    for j in range(64):
        for b in [0,1]:
            for e in [0,1]:true[j,b,(2*j)%64+(j%2^b^e)]=[.8,.2][e]
    R=r.choice([-1.,1.],size=(64,4));goal=np.c_[np.eye(4),-np.eye(4)];q=[];v=R@goal
    for h in range(6):q.append(true@v);v=q[-1].max(1)
    X=r.normal(size=(8193,96));X[:,80:]*=3;X[:,:80]=X[:,:80]*.25+S[z[:8193]]
    C,V,P,F,g,sig=build(X,u[:8192],goal,(R@goal)[z[1:8193]]);n=len(C);L=F/F.sum(1,keepdims=True)
    old=(X[-4097:,:80]>0).astype(int);train=u[4096:8192]
    fresh=np.stack([S[r.permutation(64),j] for j in range(80)],axis=1)
    good=r.choice(80,5,replace=False).tolist()
    probe=z[8192:8321];press=u[8192:8320];eps=.25*r.normal(size=(129,80))
    N=512;goals=np.arange(N)%8;idx=np.arange(N);initial=r.integers(64,size=N);warm=r.integers(2,size=(8,N));err=r.random((14,N))<.2
    noise=r.normal(size=(14,N,80))*.25;out=dict(seed=seed,n=n,good=good,probe_actions=press)
    left,right=np.triu_indices(80,1)
    def tables(h,s):
        off=np.arange(h.shape[1])
        counts=np.bincount((h+off*s).ravel(),minlength=len(off)*s).reshape(-1,s)+.01
        freq=counts/counts.sum(1,keepdims=True)
        v=((off*s+h[:-1])*2+train[:,None])*s+h[1:]
        trans=np.bincount(v.ravel(),minlength=len(off)*s*2*s).reshape(-1,s*2,s)+freq[:,None,:]
        return freq,trans/trans.sum(2,keepdims=True)
    def score(t,v):
        freq,trans=t;off=np.arange(v.shape[1])
        return np.log(trans[off,2*v[:-1]+press[:,None],v[1:]]/freq[off,v[1:]]).sum(0)
    single=tables(old,2);pair=tables(old[:,left]+2*old[:,right],4)
    for number in [0,3,4,5]:
        w=str(number);Y=fresh.copy();reliable=good[:number]
        if number:Y[:,reliable]=S[:,reliable]
        sig=(Y[probe]+eps>0).astype(int)
        def score_range(t,v,l,h):
            freq,trans=t;off=np.arange(v.shape[1])
            return np.log(trans[off,2*v[l:h]+press[l:h,None],v[l+1:h+1]]/freq[off,v[l+1:h+1]]).sum(0)
        value=score_range(pair,sig[:,left]+2*sig[:,right],0,64)
        A=np.zeros((80,80));A[left,right]=value;A+=A.T
        top=[(int(left[j]),int(right[j])) for j in np.argsort(-value)[:8]]
        scores={};details={}
        def batch(subs):
            new=sorted(set(subs)-scores.keys())
            if not new:return
            k=len(new[0]);s=2**k
            for j in range(0,len(new),100):
                cols=new[j:j+100];t=np.zeros((len(old),len(cols)),int);v=np.zeros((len(sig),len(cols)),int)
                for i in range(k):
                    pick=[c[i] for c in cols];t+=old[:,pick]*(2**i);v+=sig[:,pick]*(2**i)
                d=tables(t,s);x=score_range(d,v,0,64);y=score_range(d,v,64,128)
                for c,l,h in zip(cols,x,y):scores[c]=(l,h)
        for width,name in [(1,'narrow'),(8,'beam'),(8,'paironly')]:
            active=top[:width];pool=active[:];work=len(value)
            for size in range(3,6):
                if name=='paironly':
                    more=[]
                    for c in active:
                        delta=A[list(c)].sum(0);delta[list(c)]=-np.inf
                        more.append(tuple(sorted(c+(int(delta.argmax()),))))
                    active=sorted(set(more))
                else:
                    more=sorted({tuple(sorted(c+(i,))) for c in active for i in range(80) if i not in c})
                    batch(more);work+=len(more);active=sorted(more,key=lambda c:-scores[c][0])[:width]
                pool+=active
            for size in range(2,6):batch([c for c in pool if len(c)==size])
            best=max(pool,key=lambda c:scores[c][1])
            details[name]=dict(pool=[(c,*scores[c]) for c in pool],work=work,choice=best if scores[best][1]>0 else ())
        details.update(known=dict(choice=tuple(reliable)),unconditional=dict(choice=()),oracle=dict(choice=()))
        models={};cache={}
        for method,d in details.items():
            cols=list(d['choice']);use=bool(cols);tag='oracle' if method=='oracle' else tuple(cols)
            if tag in cache:models[method]=cache[tag];continue
            if use:
                s=2**len(cols);t=old[:,cols]@(2**np.arange(len(cols)))
                counts=np.full((n,s),.01);np.add.at(counts,(g,t),1);L=counts/counts.sum(1,keepdims=True)
            state=initial.copy();belief=np.ones((N,n))/n;log=[];loss=np.zeros(N);conf=[]
            for i in range(14):
                if use:
                    reading=Y[state][:,cols]+noise[i][:,cols];s=(reading>0)@(2**np.arange(len(cols)))
                    if i:belief=np.where(b[:,None]==0,belief@P[:,0],belief@P[:,1])
                    belief*=L[:,s].T;belief/=belief.sum(1,keepdims=True)
                if i<8:b=warm[i]
                else:
                    h=13-i;actual=q[h][state,:,goals];conf.append(belief.max(1).mean())
                    pred=actual if method=='oracle' else np.einsum('ij,ija->ia',belief,V[h].transpose(2,0,1)[goals])
                    b=pred.argmax(1);loss+=actual.max(1)-actual[idx,b]
                    log.append(dict(x=reading[:8] if use else None,values=pred[:8],truth=actual[:8],button=b[:8],state=state[:8]))
                state=(2*state)%64+(state%2^b^err[i].astype(int))
            pay=(R@goal)[state,goals]
            models[method]=cache[tag]=dict(cols=cols,exact=set(cols)==set(reliable),valid=bool(cols) and set(cols)<=set(reliable),confidence=np.mean(conf),regret=loss.mean(),reward=pay.mean(),examples=log,pay=pay[:8])
        out[w]=dict(signs=sig,models=models,details=details,reliable=reliable)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8400,8420)],default=lambda x:x.tolist(),allow_nan=False))
