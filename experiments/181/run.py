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
    good=sorted(r.choice(80,4,replace=False).tolist());rand=sorted(r.choice(80,4,replace=False).tolist())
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
    for w in ['one','none']:
        Y=fresh.copy()
        if w=='one':Y[:,good]=S[:,good]
        sig=(Y[probe]+eps>0).astype(int);unary=score(single,sig)
        value=score(pair,sig[:,left]+2*sig[:,right])
        A=np.zeros((80,80));A[left,right]=value;A+=A.T
        j=value.argmax();chosen=[int(left[j]),int(right[j])]
        while len(chosen)<4:
            gains=A[chosen].sum(0);gains[chosen]=-np.inf;chosen.append(int(gains.argmax()))
        proposals=dict(greedy=chosen,single=np.argsort(-unary)[:4].tolist(),random=rand,known=good,unconditional=[],oracle=[])
        models={}
        for method,cols in proposals.items():
            joint=0.
            if cols:
                t=old[:,cols]@(2**np.arange(4));v=sig[:,cols]@(2**np.arange(4))
                joint=score(tables(t[:,None],16),v[:,None])[0]
                counts=np.full((n,16),.01);np.add.at(counts,(g,t),1);L=counts/counts.sum(1,keepdims=True)
            use=(w=='one') if method=='known' else joint>0
            state=initial.copy();belief=np.ones((N,n))/n;log=[];loss=np.zeros(N);conf=[]
            for i in range(14):
                if use:
                    reading=Y[state][:,cols]+noise[i][:,cols];s=(reading>0)@(2**np.arange(4))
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
            models[method]=dict(cols=cols,score=joint,use=bool(use),hits=len(set(cols)&set(good)) if w=='one' else 0,confidence=np.mean(conf),regret=loss.mean(),reward=pay.mean(),examples=log,pay=pay[:8])
        out[w]=dict(signs=sig,single=unary,pair=value,models=models)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8300,8320)],default=lambda x:x.tolist(),allow_nan=False))
