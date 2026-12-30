from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'177/run.py'))
group=a['group']
def build(X,u,goal):
    train=X[-4097:];actions=u[-4096:];stats=[]
    for b in range(2):
        x=X[:-1][u==b];y=X[1:][u==b];h=np.c_[x,np.ones(len(x))];stats.append((h.T@h,h.T@y))
    g,enc=a['encode'](train,a['fit'](stats));n=g.max()+1
    H=np.eye(n)[g];centers=(H.T@train)/H.sum(0)[:,None]
    counts=np.zeros((n,2,n));np.add.at(counts,(g[:-1],actions,g[1:]),1)
    q=np.zeros((n,2,8));np.add.at(q,(g[:-1],actions),train[1:,:4]@goal)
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
    goal=np.c_[np.eye(4),-np.eye(4)];q=[];v=S[:,:4]@goal
    for h in range(6):q.append(true@v);v=q[-1].max(1)
    X=r.normal(size=(8193,96));X[:,80:]*=3;X[:,:80]=X[:,:80]*.25+S[z[:8193]]
    C,V,P,F,g,sig=build(X,u[:8192],goal);n=len(C);L=F/F.sum(1,keepdims=True)
    perm=r.permutation(n);Q=P[perm][:,:,perm]
    label=np.bincount(z[4096:8193]*n+g,minlength=64*n).reshape(64,n).argmax(1)
    table={};keys=np.zeros(4097,int)
    for i,j in enumerate(sig):
        keys[i]=int(j)+32*((keys[i-1]%1024) if i else 0)+16*(int(u[4095+i]) if i else 0)
        for length,cap in [(2,512),(3,16384)]:
            if i>=length-1:table.setdefault((length,int(keys[i]%cap)),np.zeros(n))[g[i]]+=1
    for key in table:table[key]/=table[key].sum()
    N=1024;goals=np.arange(N)%8;ids=np.arange(N);initial=r.integers(64,size=N)
    warm=r.integers(2,size=(8,N));err=r.random((14,N))<.2
    noise=r.normal(size=(14,N,96));noise[:,:,:80]*=.25;noise[:,:,80:]*=3
    out=dict(seed=seed,n=n,keys=len(table),labels=label)
    for w,means in dict(original=S,remap=B,broken=r.choice([-1.,1.],size=S.shape)).items():
        models={}
        for method in ['stored','anchor','history','shuffle','lookup','oracle']:
            state=initial.copy();key=np.zeros(N,int);post=np.ones((N,n))/n;log=[];stats=[]
            for i in range(14):
                x=noise[i].copy();x[:,:80]+=means[state];s=(x[:,:4]>0)@(2**np.arange(4))
                key=s+32*(key%512)+(16*b if i else 0)
                static=F[:,s].T;static=static/static.sum(1,keepdims=True)
                if method in ['history','shuffle']:
                    if i:
                        D=P if method=='history' else Q
                        post=np.where(b[:,None]==0,post@D[:,0],post@D[:,1])
                    post*=L[:,s].T;post/=post.sum(1,keepdims=True)
                elif method=='lookup':
                    post=np.array([table.get((3,int(v)),table.get((2,int(v%512)),static[j])) for j,v in enumerate(key)]) if i>=2 else static
                elif method=='stored':post=np.eye(n)[((C*C).sum(1)-2*x@C.T).argmin(1)]
                else:post=static
                if i<8:b=warm[i]
                else:
                    h=13-i;actual=q[h][state,:,goals]
                    value=actual if method=='oracle' else np.einsum('ij,ija->ia',post,V[h].transpose(2,0,1)[goals])
                    b=value.argmax(1);loss=actual.max(1)-actual[ids,b]
                    stats.append([loss.mean(),(loss<1e-10).mean(),post.max(1).mean(),(post.argmax(1)==label[state]).mean(),post[ids,label[state]].mean()])
                    log.append(dict(state=state[:8],readings=x[:8],scores=value[:8],truth=actual[:8],press=b[:8],belief=post[:8] if method!='oracle' else None))
                state=(2*state)%64+(state%2^b^err[i].astype(int))
            stats=np.array(stats);pay=(S[:,:4]@goal)[state,goals]
            models[method]=dict(regret=stats[:,0].sum(),agree=stats[:,1].mean(),confidence=stats[:,2].mean() if method!='oracle' else None,accuracy=stats[:,3].mean() if method!='oracle' else None,mass=stats[:,4].mean() if method!='oracle' else None,reward=pay.mean(),examples=log,terminal=pay[:8])
        out[w]=models
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8100,8120)],default=lambda x:x.tolist(),allow_nan=False))
