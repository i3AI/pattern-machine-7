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
    old=(X[-4097:,:80].reshape(-1,20,4)>0)@(2**np.arange(4))
    counts=np.full((20,n,16),.01);pairs=np.zeros((20,16,2,16));ids=np.arange(20)
    for j in ids:
        np.add.at(counts[j],(g,old[:,j]),1)
        np.add.at(pairs[j],(old[:-1,j],u[4096:8192],old[1:,j]),1)
    L=counts/counts.sum(2,keepdims=True);freq=counts.sum(1)/counts.sum((1,2))[:,None]
    pairs+=freq[:,None,None,:];pairs/=pairs.sum(3,keepdims=True)
    M=S.reshape(64,20,4);fresh=np.stack([M[r.permutation(64),j] for j in ids],axis=1);good=int(r.integers(20));rand=int(r.integers(20))
    probe=z[8192:8321];press=u[8192:8320];eps=.25*r.normal(size=(129,20,4))
    N=512;goals=np.arange(N)%8;idx=np.arange(N);initial=r.integers(64,size=N);warm=r.integers(2,size=(8,N));err=r.random((14,N))<.2
    noise=r.normal(size=(14,N,20,4))*.25;out=dict(seed=seed,n=n,good=good,probe_actions=press)
    for w in ['one','none']:
        Y=fresh.copy()
        if w=='one':Y[:,good]=M[:,good]
        sig=(Y[probe]+eps>0)@(2**np.arange(4));post=np.ones((20,n))/n;history=np.zeros(20);pair=np.zeros(20);checks=[]
        for i,s in enumerate(sig):
            if i:
                post=post@P[:,press[i-1]];pair+=np.log(pairs[ids,sig[i-1],press[i-1],s]/freq[ids,s])
            post*=L[ids,:,s];total=post.sum(1);post/=total[:,None]
            if i:history+=np.log(total/freq[ids,s])
            if i in [8,32,128]:
                tv=abs(np.eye(16)[sig[:i+1]].mean(0)-freq).sum(1)/2
                checks.append(dict(history=history.copy(),pair=pair.copy(),tv=tv))
        def pick(y):return int(y.argmax()) if y.max()>0 else -1
        choices=dict(history=pick(history),pair=pick(pair),marginal=int(tv.argmin()),random=rand,known=good if w=='one' else -1,unconditional=-1,oracle=-2)
        models={};cache={}
        for method,k in choices.items():
            if k in cache:models[method]=cache[k];continue
            state=initial.copy();belief=np.ones((N,n))/n;log=[];loss=np.zeros(N)
            for i in range(14):
                if k>=0:
                    reading=Y[state,k]+noise[i,:,k];s=(reading>0)@(2**np.arange(4))
                    if i:belief=np.where(b[:,None]==0,belief@P[:,0],belief@P[:,1])
                    belief*=L[k,:,s];belief/=belief.sum(1,keepdims=True)
                if i<8:b=warm[i]
                else:
                    h=13-i;actual=q[h][state,:,goals]
                    value=actual if k==-2 else np.einsum('ij,ija->ia',belief,V[h].transpose(2,0,1)[goals])
                    b=value.argmax(1);loss+=actual.max(1)-actual[idx,b]
                    log.append(dict(x=reading[:8] if k>=0 else None,values=value[:8],truth=actual[:8],button=b[:8],state=state[:8]))
                state=(2*state)%64+(state%2^b^err[i].astype(int))
            pay=(R@goal)[state,goals]
            models[method]=cache[k]=dict(group=k,regret=loss.mean(),reward=pay.mean(),examples=log,pay=pay[:8])
        out[w]=dict(scores=checks,signs=sig,models=models)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8200,8220)],default=lambda x:x.tolist(),allow_nan=False))
