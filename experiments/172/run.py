from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'163/run.py'))
def dist(x,c):return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*(x@c.T)
def kmeans(x,r):
    best=np.inf
    for _ in range(2):
        c=[x[r.integers(len(x))]];d=np.full(len(x),np.inf)
        for j in range(31):
            d=np.minimum(d,((x-c[-1])**2).sum(1));c.append(x[r.choice(len(x),p=d/d.sum())])
        c=np.array(c)
        for j in range(15):
            g=dist(x,c).argmin(1);Z=np.eye(32)[g];n=Z.sum(0)
            c=np.where(n[:,None]>0,(Z.T@x)/np.maximum(n[:,None],1),c)
        D=dist(x,c);score=D.min(1).sum()
        if score<best:best=score;centers=c.copy()
    return centers
def plan(g,obs,u,test,true,goal,oracle,repeat):
    c=np.zeros((32,2,32));np.add.at(c,(g[:-1],u,g[1:]),1)
    count=c.sum(2);q=np.zeros((32,2,32));np.add.at(q,(g[:-1],u),obs)
    q=np.where(count[:,:,None]>0,q/np.maximum(count[:,:,None],1),obs.mean(0))
    actual=goal;steps=[];m=np.arange(32);noisy=test
    for h in range(6):
        if h:
            if repeat:
                j=a['cluster'](a['prob'](c).reshape(len(c),-1));m=j[m]
            else:j=np.arange(len(c))
            agg=a['pool'](c,j);q=a['prob'](agg)@v;c=a['compress'](agg,j)
        v=q.max(1);buttons=q.argmax(1);pi=np.eye(32)[m[noisy]].mean(1)[:,:len(v)]@buttons
        R=true@actual;actual=(1-pi)*R[:,0]+pi*R[:,1]
        steps.append(dict(groups=len(v),regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[noisy[:4,:3]],0],actual=actual[:4,0]))
    return dict(steps=steps,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
def run(seed):
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(64,80));u=r.integers(2,size=8192);z=[r.integers(64)]
    for b,e in zip(u,r.random(len(u))<.2):
        j=z[-1];z.append((2*j)%64+(j%2^int(b)^int(e)))
    z=np.array(z);true=np.zeros((64,2,64))
    for j in range(64):
        for b in [0,1]:
            for e in [0,1]:true[j,b,(2*j)%64+(j%2^b^e)]=[.8,.2][e]
    index=np.r_[z,np.repeat(np.arange(64),64)];D=r.normal(size=(len(index),96));W=r.normal(size=(96,192));W/=np.linalg.norm(W,axis=0)
    channels=r.choice(80,32,replace=False);sign=r.choice([-1,1],32);goal=S[:,channels]*sign
    oracle=[];v=goal
    for h in range(6):v=(true@v).max(1);oracle.append(v)
    out=dict(seed=seed,channel=channels[0],sign=sign[0],oracle=np.mean(v),optimal=v[:4,0])
    for w,scale in [('loud',3)]:
        X=D*.25;X[:,:80]+=S[index];X[:,80:]=scale*D[:,80:]
        train=X[:len(z)];obs=train[1:,channels]*sign;pred=[]
        for b in [0,1]:
            x=train[:-1][u==b];y=train[1:][u==b];p=x-x.mean(0)
            F=np.linalg.solve(p.T@p+100*np.eye(96),p.T@(y-y.mean(0)))
            pred.append((X-x.mean(0))@F+y.mean(0))
        Y=np.hstack(pred);A=Y[:len(z)];ids=[int(dist(A,A.mean(0,keepdims=True)).argmin())]
        norms=(A*A).sum(1);delta=np.full(len(A),np.inf)
        for _ in range(31):
            b=A[ids[-1]];delta=np.minimum(delta,norms+b@b-2*(A@b));ids.append(int(delta.argmax()))
        start=A[ids];G=np.eye(32)[dist(A,start).argmin(1)];H=np.eye(32)[z%32]
        def means(U,V):return (U.T@V)/U.sum(0)[:,None]
        centers=dict(original=kmeans(A,np.random.default_rng(seed+10000)),seed=start,cover=means(G,A),labeled=means(H,A),rawlabel=means(H,train))
        out['endings']=(z[ids]%32);out['selected']=len(set(z[ids]%32))
        result=dict(inputs=X[len(z):].reshape(64,64,96)[:4,:3],examples=[],models={})
        for b in [0,1]:
            j=np.where(u==b)[0][0];result['examples'].append(dict(action=b,input=X[j],output=pred[b][j],observed=X[j+1]))
        for k in list(centers)+['given']:
            if k=='given':codes=index%32;gap=None
            else:
                d=dist(X if k=='rawlabel' else Y,centers[k]);codes=d.argmin(1);gap=d[len(z):].reshape(64,64,32)[:4,:3]
            g=codes[:len(z)];test=codes[len(z):].reshape(64,64)
            counts=np.bincount(test.ravel()*32+index[len(z):]%32,minlength=1024).reshape(32,32)
            result['models'][k]=dict(agreement=(np.eye(32)[test].mean(1)**2).sum(1).mean(),purity=counts.max(1).sum()/counts.sum(),codes=test[:4,:3],distances=gap)
            for name in ['flat','repeat']:result['models'][k][name]=plan(g,obs,u,test,true,goal,oracle,name=='repeat')
        out[w]=result
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(7400,7420)],default=lambda x:x.tolist(),allow_nan=False))
