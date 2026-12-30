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
    return centers,np.array(values)[[0,5]],.99*a['a']['a']['prob'](counts)+.01/n,table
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
    ref=np.array(q)[[0,5]];X=r.normal(size=(len(z),96));X[:,80:]*=3;X[:,:80]=X[:,:80]*.25+S[z]
    X[8704:12800,:80]+=B[z[8704:12800]]-S[z[8704:12800]]
    # Final training reading precedes the first scored decision.
    C,V,P,F=build(X[:8193],u[:8192],goal);n=len(C);L=F/F.sum(1,keepdims=True)
    perm=r.permutation(n);Q=P[perm][:,:,perm];post=sh=np.ones(n)/n
    out=dict(seed=seed,n=n,table=F,intervals=[])
    for start in range(8192,len(u),512):
        stop=start+512
        # At the first tick of a new regime do not include the new observation in a fit.
        if start==8192:cf,vf=C,V
        else:cf,vf,_,_=build(X[start-4097:start],u[start-4097:start-1],goal)
        rows={};samples=[];flags=[]
        for i in range(start,stop):
            x=X[i];sig=int((x[:4]>0)@(2**np.arange(4)));b=u[i-1]
            static=F[:,sig]/F[:,sig].sum()
            post=(post@P[:,b])*L[:,sig];post/=post.sum()
            sh=(sh@Q[:,b])*L[:,sig];sh/=sh.sum()
            idx=((C-x)**2).sum(1).argmin();fresh=((cf-x)**2).sum(1).argmin()
            gate=((C[idx,:80]-x[:80])**2).mean()>1;flags.append(gate)
            actual=ref[:,z[i]]
            models=dict(stored=V[:,idx],anchor=np.einsum('n,hnag->hag',static,V),history=np.einsum('n,hnag->hag',post,V),shuffle=np.einsum('n,hnag->hag',sh,V),fresh=vf[:,fresh],oracle=actual)
            models['gate']=models['history'] if gate else models['stored']
            for k,d in models.items():
                chosen=d.argmax(1);loss=actual.max(1)-np.take_along_axis(actual,chosen[:,None,:],axis=1)[:,0]
                rows.setdefault(k,[]).append(loss.mean(1))
            if i-start<3:samples.append(dict(x=x,previous=int(b),sig=sig,post=post,static=static,gate=bool(gate),values={k:v[:,:,0] for k,v in models.items()}))
        out['intervals'].append(dict(start=start-8192,examples=samples,gate=np.mean(flags),fresh=len(cf),scores={k:np.mean(v,0) for k,v in rows.items()}))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8000,8020)],default=lambda x:x.tolist(),allow_nan=False))
