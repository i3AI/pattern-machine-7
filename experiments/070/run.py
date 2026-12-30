from pathlib import Path
import numpy as np,json,math,importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'069/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
H=m.H
def select(total,on):
    def recurse(length,suffix):
        ix=H[H%2**length==suffix];n=total[ix].sum();k=on[ix].sum()
        ev=math.lgamma(k+.5)+math.lgamma(n-k+.5)-math.lgamma(n+1)-math.log(math.pi)
        if length==8:return ev,[(ix,suffix+256)]
        a,u=recurse(length+1,suffix);b,v=recurse(length+1,suffix+2**length)
        if a+b>ev:return a+b-math.log(2),u+v
        return ev-math.log(2),[(ix,suffix+2**length)]
    z=np.zeros(256,int)
    for ix,k in recurse(0,0)[1]:z[ix]=k
    return m.codes(z)
def project(p,T):
    M=(1-p[:,None])*T[0]+p[:,None]*T[1]
    run=last=p.copy()
    for j in range(5):
        if j<3:run=p*(T[1]@run)
        last=M@last
    return np.array([p,run,last])
def world(seed,opposite):
    rng=np.random.default_rng(seed)
    words=rng.choice(32,2,replace=False)
    p=np.full(256,.5)
    p[H%32==words[0]]=.85 if opposite else .90
    p[H%32==words[1]]=.15 if opposite else .90
    truth=m.tree(p)
    true=project(p,np.eye(256)[m.nxt.T])
    # Independent enumeration for all 64 paths from each history.
    values=np.zeros((2,256))
    for k in range(64):
        h=H;w=np.ones(256)
        for j in range(5,-1,-1):
            b=k>>j&1;w*=p[h] if b else 1-p[h];h=m.nxt[h,b]
        values+=np.array([[k>=60],[k%2]])*w
    assert np.allclose(values,true[1:])
    x=np.zeros(69640,int);x[0]=rng.integers(256)
    for i,u in enumerate(rng.random(len(x)-1)):x[i+1]=(2*x[i]+(u<p[x[i]]))%256
    y=np.stack([x[1:-5]%2,(x[4:-2]%16==15).astype(int),x[6:]%2])
    labels=rng.integers(2,size=(100,256));split=(rng.random((100,256)).argsort(1)<32).astype(float)
    out=[]
    for N in [4096,65536]:
        counts=lambda a:np.bincount(a,minlength=256)
        total=counts(x[:N]);on=counts(x[:N][y[0,:N]==1]);leaf=select(total,on)
        refined,trace=m.refine(leaf)
        T=x[N:N+4096];target=y[:,N:N+4096];rare=p[T]!=.5
        sel=np.r_[0,1,2,np.where(rare)[0][:2]]
        def estimate(c):return (np.bincount(c,weights=on)+.5)/(np.bincount(c,weights=total)+1)
        def score(c,z):
            f=z[:,T]
            return dict(size=int(c.max()+1),conflict=m.kernel(c)[1],exact=int(np.array_equal(c[:,None]==c,truth[:,None]==truth)),
                error=((f-target)**2).mean(1).tolist(),distance=((f-true[:,T])**2).mean(1).tolist(),
                rare=((f[0,rare]-p[T[rare]])**2).mean(),null=m.rewards(c,split,labels)[0],
                examples=f[:,sel].round(6).tolist(),map=c.tolist())
        models={}
        u=estimate(leaf)[leaf];forecasts={}
        for name,c in dict(raw=H,three=H%8,leaf=leaf,refined=refined,tied=refined,window=H,given=truth).items():
            n=c.max()+1;dest,conflict=m.kernel(c)
            P=np.eye(n)[dest.T]
            if name=='leaf':
                for b,num in enumerate([total-on,on]):
                    W=np.bincount(c*n+c[m.nxt[:,b]],weights=num,minlength=n*n).reshape(n,n)
                    Q=W.sum(1,keepdims=True)
                    P[b]=np.where(Q,W/np.maximum(Q,1),np.eye(n))
            else:assert conflict==0
            prob=u[np.unique(c,return_index=True)[1]] if name in ['window','tied'] else estimate(c)
            z=project(prob,P)[:,c];forecasts[name]=z
            models[name]=score(c,z)
        assert abs(forecasts['tied']-forecasts['window']).max()<=1e-10
        z=[]
        for h,t in zip([1,4,6],y):
            stop=N-h+1;v=x[:stop]
            z.append((counts(v[t[:stop]==1])+.5)/(counts(v)+1))
        models['direct']=score(H,np.array(z))
        out.append(dict(n=N,models=models,trace=trace,history=T[sel].tolist(),actual=target[:,sel].tolist(),
                        truth=true[:,T[sel]].round(6).tolist()))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,same=world(i,False),opposite=world(i,True)) for i in range(1360,1380)]))
