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
    train=X[:len(z)];T=X[len(z):];obs=train[1:,channels]*sign
    baseline=[];out['codes']={};decisions={}
    for k,standard,factor in [('original',False,1),('standard',True,1),('repair',True,1),('original8',False,8),('standard8',True,8)]:
        series=train;steps=[];policy=[];actual=goal
        for h in range(6):
            nextcodes,p,level=unit(series,u,standard,factor,baseline[h] if k=='repair' else None)
            if k=='original':baseline.append(nextcodes)
            if not h:
                g=nextcodes;H=np.eye(g.max()+1)[g];C=(H.T@train)/H.sum(0)[:,None]
                test=((C*C).sum(1)-2*T@C.T).argmin(1).reshape(64,64)
                out['codes'][k]=test[:4,:3];m=np.arange(H.shape[1]);freq=np.eye(H.shape[1])[test].mean(1)
                q=p[:,:,channels]*sign;level.update(sumerror=0.,negative=0.)
                if k=='original':
                    out['models']['mixed']=a['plan'](g,obs,u,test,true,goal,oracle,True,test)
                    out['codes']['mixed']=test[:4,:3]
            else:
                mapping=nextcodes[np.unique(codes,return_index=True)[1]]
                assert np.array_equal(mapping[codes],nextcodes)
                m=mapping[m];level.update(sumerror=np.abs(p.sum(2)-1).max(),negative=min(0.,p.min()))
                assert p.min()>-1e-9
                q=p@v
            codes=nextcodes;series=np.eye(codes.max()+1)[codes]
            v=q.max(1);buttons=q.argmax(1);pi=freq@buttons[m];R=true@actual
            policy.append(buttons[m[test]].astype(bool))
            actual=(1-pi)*R[:,0]+pi*R[:,1]
            steps.append(dict(level,regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[test[:4,:3]],0],actual=actual[:4,0]))
        decisions[k]=np.array(policy)
        out['models'][k]=dict(steps=steps,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
    for k in ['original','standard']:out[k+'diff']=(decisions[k]!=decisions[k+'8']).mean()
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8600,8620)],default=lambda x:x.tolist(),allow_nan=False))
