from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'177/run.py'))
group=a['group']
def unit(x,u,standard,factor,fixed=None):
    A=x[:-1]*factor;B=x[1:];sd=np.maximum(x.std(0),1e-9);ys=[];examples=[]
    scale=np.maximum((x*factor).std(0),1e-9) if standard else 1.
    A=A/scale
    for b in [0,1]:
        mask=u==b;X=A[mask];Y=B[mask];mu=X.mean(0);T=X-mu
        W=np.linalg.solve(T.T@T+100*np.eye(T.shape[1]),T.T@(Y-Y.mean(0)))
        y=(x*factor/scale-mu)@W+Y.mean(0);ys.append(y)
        j=np.where(mask)[0][0];examples.append(dict(input=A[j],forecast=y[j],next=B[j]))
    y=np.stack(ys,1);profiles=(y/sd).reshape(len(y),-1)
    if fixed is not None:g=fixed;n=g.max()+1
    else:
        p,meta=group(profiles,len(x));n=p.max()+1;H=np.eye(n)[p]
        m=group((H.T@profiles)/H.sum(0)[:,None],n)[0];g=m[p]
    H=np.eye(g.max()+1)[g]
    pooled=((H.T@y.reshape(len(y),-1))/H.sum(0)[:,None]).reshape(H.shape[1],2,-1)
    return g,pooled,dict(examples=examples,provisional=n,groups=H.shape[1],width=x.shape[1])
def dynamics():
    states=[(i,j) for i in range(8) for j in range(8) if i!=j];lookup={x:i for i,x in enumerate(states)}
    P=np.zeros((56,2,56));phys=np.array([lookup[tuple(sorted(x))] for x in states]);phys=np.unique(phys,return_inverse=True)[1]
    for i,x in enumerate(states):
        for b in range(2):
            for obj in range(2):
                for e in range(2):
                    y=list(x);d=(y[obj]+(-1 if b^e else 1))%8
                    if d!=y[1-obj]:y[obj]=d
                    for t in [tuple(y),tuple(y[::-1])]:P[i,b,lookup[t]]+=[.8,.2][e]/4
    assert np.unique((P@np.eye(28)[phys]).reshape(56,-1),axis=0).shape[0]==28
    return P,phys,states
def run(seed):
    r=np.random.default_rng(seed);true,phys,states=dynamics()
    S=r.choice([-1.,1.],size=(56,80));u=r.integers(2,size=8192);z=[r.integers(56)]
    cdf=true.cumsum(2)
    for b,h in zip(u,r.random(len(u))):z.append(int((cdf[z[-1],b]<h).sum()))
    z=np.array(z);ix=np.r_[z,np.repeat(np.arange(56),64)]
    X=r.normal(size=(len(ix),96));X[:,:80]=.25*X[:,:80]+S[ix];X[:,80:]*=3
    train=X[:len(z)];T=X[len(z):];channels=r.choice(80,32,replace=False);sign=r.choice([-1,1],32);goal=S[:,channels]*sign;oracle=[];v=goal
    for _ in range(6):v=(true@v).max(1);oracle.append(v)
    ids=[0,7,1,14];out=dict(seed=seed,states=[states[i] for i in ids],channel=channels[0],sign=sign[0],optimal=v[ids,0],inputs=T.reshape(56,64,96)[ids,:3],models={})
    series=train;maps=[];pred=[];examples=[]
    for h in range(6):
        g,p,info=unit(series,u,True,1);pred.append(p);maps.append(g);examples.append(info['examples']);series=np.eye(g.max()+1)[g]
    out['examples']=examples;H=np.eye(maps[0].max()+1)[maps[0]]
    C=(H.T@train)/H.sum(0)[:,None];test=((C*C).sum(1)-2*T@C.T).argmin(1).reshape(56,64)
    confusion=np.eye(len(C))[test].mean(1).T@np.eye(28)[phys]/2
    out.update(purity=confusion.max(1).sum()/28,agreement=(confusion**2).sum()/28,confusion=confusion,first=len(C))
    for k in ['common','terminal','upper','both','flat','given','ordered']:
        stream=phys[z] if k=='given' else z if k=='ordered' else maps[0]
        inp=np.repeat(phys[:,None],64,1) if k=='given' else np.repeat(np.arange(56)[:,None],64,1) if k=='ordered' else test
        n=stream.max()+1;freq=np.eye(n)[inp].mean(1);m=np.arange(n);actual=goal;steps=[]
        for h in range(6):
            codes=stream if k in ['flat','given','ordered'] else maps[h];N=codes.max()+1
            if h:
                j=codes[np.unique(prev,return_index=True)[1]];assert np.array_equal(j[prev],codes);m=j[m]
            if (h==0 and k in ['common','upper']) or (h and k in ['common','terminal']):
                q=pred[h]@v if h else pred[h][:,:,channels]*sign
            else:
                y=np.eye(prev.max()+1)[prev[1:]] if h else train[1:,channels]*sign
                p=np.zeros((N,2,y.shape[1]));np.add.at(p,(codes[:-1],u),y)
                count=np.bincount(codes[:-1]*2+u,minlength=2*N).reshape(N,2,1)
                p=np.where(count>0,p/np.maximum(1,count),y.mean(0));q=p@v if h else p
            v=q.max(1);buttons=q.argmax(1);pi=freq@buttons[m];R=true@actual
            if not h:err=np.mean(np.abs(np.einsum('ij,jab->iab',freq,q)-R))
            actual=(1-pi)*R[:,0]+pi*R[:,1]
            steps.append(dict(groups=N,regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[inp[ids,:3]],0],actual=actual[ids,0]))
            prev=codes
        out['models'][k]=dict(codes=inp[ids,:3],steps=steps,error=err,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8700,8720)],default=lambda x:x.tolist(),allow_nan=False))
