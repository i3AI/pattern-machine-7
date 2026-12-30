from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'177/run.py'))
group=a['group']
def unit(x,u,mode,r):
    A=x[:-1];B=x[1:];sd=np.maximum(x.std(0),1e-9);ys=[];examples=[]
    for b in [0,1]:
        mask=u==b;X=A[mask];Y=B[mask];mu=X.mean(0);T=X-mu
        W=np.linalg.solve(T.T@T+100*np.eye(T.shape[1]),T.T@(Y-Y.mean(0)))
        y=(x-mu)@W+Y.mean(0);ys.append(y)
        j=np.where(mask)[0][0];examples.append(dict(input=A[j],forecast=y[j],next=B[j]))
    y=np.stack(ys,1);profiles=(y/sd).reshape(len(y),-1)
    if mode=='hold':g=x.argmax(1);n=x.shape[1]
    else:
        p,meta=group(profiles,len(x));n=p.max()+1;H=np.eye(n)[p]
        m=group((H.T@profiles)/H.sum(0)[:,None],n)[0];g=m[p]
        if mode=='random':
            ix=x.argmax(1);first=np.unique(ix,return_index=True)[1]
            g=r.permutation(g[first])[ix]
    H=np.eye(g.max()+1)[g]
    pooled=((H.T@y.reshape(len(y),-1))/H.sum(0)[:,None]).reshape(H.shape[1],2,-1)
    return g,pooled,dict(examples=examples,provisional=n,groups=H.shape[1],width=x.shape[1])
def run(seed):
    N=64;K=32
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(64,80));u=r.integers(2,size=8192);z=[r.integers(64)]
    for b,e in zip(u,r.random(len(u))<.2):
        j=z[-1];z.append((2*j)%64+(j%2^int(b)^int(e)))
    z=np.array(z);true=np.zeros((64,2,64))
    for j in range(64):
        for b in [0,1]:
            for e in [0,1]:true[j,b,(2*j)%64+(j%2^b^e)]=[.8,.2][e]
    index=np.r_[z,np.repeat(np.arange(64),64)];X=r.normal(size=(len(index),96));X[:,:80]=.25*X[:,:80]+S[index];X[:,80:]*=3
    channels=r.choice(80,32,replace=False);sign=r.choice([-1,1],32);goal=S[:,channels]*sign
    oracle=[];v=goal
    for h in range(6):v=(true@v).max(1);oracle.append(v)
    out=dict(seed=seed,channel=channels[0],sign=sign[0],optimal=v[:4,0],inputs=X[len(z):].reshape(64,64,96)[:4,:3],models={},examples=[])
    train=X[:len(z)];T=X[len(z):];g,initial,info=unit(train,u,'common',r)
    H=np.eye(g.max()+1)[g];C=(H.T@train)/H.sum(0)[:,None]
    test=((C*C).sum(1)-2*T@C.T).argmin(1).reshape(64,64)
    out.update(first=info,codes=test[:4,:3]);obs=train[1:,channels]*sign
    for k in ['flat','mixed']:
        out['models'][k]=a['plan'](g,obs,u,test,true,goal,oracle,k=='mixed',test)
    for k in ['common','hold','random']:
        codes=g;series=H;freq=np.eye(H.shape[1])[test].mean(1);m=np.arange(H.shape[1]);steps=[];actual=goal
        for h in range(6):
            if not h:
                q=initial[:,:,channels]*sign;level=info;level['sumerror']=None
            else:
                nextcodes,p,level=unit(series,u,k,r)
                mapping=nextcodes[np.unique(codes,return_index=True)[1]]
                assert np.array_equal(mapping[codes],nextcodes)
                codes=nextcodes;series=np.eye(codes.max()+1)[codes];m=mapping[m]
                level['sumerror']=np.abs(p.sum(2)-1).max()
                assert p.min()>-1e-9
                q=p@v
            v=q.max(1);buttons=q.argmax(1);pi=freq@buttons[m];R=true@actual
            actual=(1-pi)*R[:,0]+pi*R[:,1]
            steps.append(dict(level,regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[test[:4,:3]],0],actual=actual[:4,0]))
        out['models'][k]=dict(steps=steps,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8500,8520)],default=lambda x:x.tolist(),allow_nan=False))
