from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'163/run.py'))
def cover(A,k):
    norms=(A*A).sum(1);ids=[int(((A-A.mean(0))**2).sum(1).argmin())];delta=np.full(len(A),np.inf)
    for _ in range(k-1):
        b=A[ids[-1]];delta=np.minimum(delta,norms+b@b-2*(A@b));ids.append(int(delta.argmax()))
    def dist(x,c):return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*x@c.T
    G=np.eye(k)[dist(A,A[ids]).argmin(1)]
    return (G.T@A)/G.sum(0)[:,None]
def group(X,n,reverse=False):
    A=X/np.maximum(1e-12,np.linalg.norm(X,axis=1,keepdims=True))
    centers=np.zeros((128,X.shape[1]));count=np.zeros(128);k=0;hits=0;ids=[]
    for i in (reversed(range(n)) if reverse else range(n)):
        x=A[i];score=centers[:k]@x;b=score.argmax() if k else 0
        if not k or score[b]<.85:
            if k<128:b=k;k+=1;ids.append(i)
            else:hits+=1
        count[b]+=1;centers[b]+=(x-centers[b])/count[b]
    result=(A@centers[:k].T).argmax(1);kept=np.unique(result[:n])
    return (A@centers[kept].T).argmax(1),dict(hits=hits,initial=k,ids=ids,kept=kept)
def plan(g,obs,u,test,true,goal,oracle,repeat):
    n=g.max()+1;c=np.zeros((n,2,n));np.add.at(c,(g[:-1],u,g[1:]),1)
    count=c.sum(2);q=np.zeros((n,2,32));np.add.at(q,(g[:-1],u),obs)
    q=np.where(count[:,:,None]>0,q/np.maximum(count[:,:,None],1),obs.mean(0))
    actual=goal;steps=[];m=np.arange(n);freq=np.eye(n)[test].mean(1)
    for h in range(6):
        if h:
            if repeat:
                j,_=group(a['prob'](c).reshape(len(c),-1),len(c));m=j[m]
                if j.max()+1==len(c):repeat=False
            else:j=np.arange(len(c))
            agg=a['pool'](c,j);q=a['prob'](agg)@v;c=a['compress'](agg,j)
        v=q.max(1);buttons=q.argmax(1);pi=freq@buttons[m]
        R=true@actual;actual=(1-pi)*R[:,0]+pi*R[:,1]
        steps.append(dict(groups=len(v),regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[test[:4,:3]],0],actual=actual[:4,0]))
    return dict(steps=steps,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
def world(seed,scale):
    L=6
    N=2**L;K=N//2
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(N,80));u=r.integers(2,size=8192);z=[r.integers(N)]
    for b,e in zip(u,r.random(len(u))<.2):
        j=z[-1];z.append((2*j)%N+(j%2^int(b)^int(e)))
    z=np.array(z);true=np.zeros((N,2,N))
    for j in range(N):
        for b in [0,1]:
            for e in [0,1]:true[j,b,(2*j)%N+(j%2^b^e)]=[.8,.2][e]
    index=np.r_[z,np.repeat(np.arange(N),64)];D=r.normal(size=(len(index),96));W=r.normal(size=(96,192));W/=np.linalg.norm(W,axis=0)
    channels=r.choice(80,32,replace=False);sign=r.choice([-1,1],32);goal=S[:,channels]*sign
    oracle=[];v=goal
    for h in range(6):v=(true@v).max(1);oracle.append(v)
    out=dict(seed=seed,channel=channels[0],sign=sign[0],oracle=np.mean(v),optimal=v[:4,0])
    for scale in [scale]:
        X=D*.25;X[:,:80]+=S[index];X[:,80:]=scale*D[:,80:]
        train=X[:len(z)];obs=train[1:,channels]*sign;pred=[]
        for b in [0,1]:
            x=train[:-1][u==b];y=train[1:][u==b];p=x-x.mean(0)
            F=np.linalg.solve(p.T@p+100*np.eye(96),p.T@(y-y.mean(0)))
            pred.append((X-x.mean(0))@F+y.mean(0))
        Y=np.hstack(pred);gain=np.zeros(96);examples=[]
        for b in [0,1]:
            tr=np.where(u[:6144]==b)[0];val=6144+np.where(u[6144:]==b)[0]
            x=train[tr];y=train[tr+1];p=x-x.mean(0)
            F=np.linalg.solve(p.T@p+100*np.eye(96),p.T@(y-y.mean(0)))
            forecast=(train[val]-x.mean(0))@F+y.mean(0)
            gain+=(((train[val+1]-y.mean(0))**2-(forecast-train[val+1])**2).sum(0))/2048
            examples.append(dict(input=train[val[0]],output=forecast[0],observed=train[val[0]+1],constant=y.mean(0)))
        keep=gain>0;rand=np.random.default_rng(seed+20000).permutation(keep)
        out.update(gain=gain,keep=keep,random=rand,validation=examples)
        result=dict(inputs=X[len(z):].reshape(N,64,96)[:4,:3],examples=[],models={})
        for b in [0,1]:
            j=np.where(u==b)[0][0];result['examples'].append(dict(action=b,input=X[j],output=pred[b][j],observed=X[j+1]))
        for k in ['all','select','random','scale','signal','given']:
            meta=dict(hits=0)
            if k=='given':codes=index%K
            else:
                mask=dict(select=keep,random=rand,signal=np.arange(96)<80).get(k,np.ones(96,bool))
                features=Y/np.tile(train.std(0),2) if k=='scale' else Y[:,np.tile(mask,2)]
                if features.shape[1]==0:features=np.ones((len(Y),1))
                codes,meta=group(features,len(z))
            g=codes[:len(z)];test=codes[len(z):].reshape(N,64);n=g.max()+1
            counts=np.bincount(test.ravel()*K+index[len(z):]%K,minlength=n*K).reshape(n,K)
            result['models'][k]=dict(agreement=(np.eye(n)[test].mean(1)**2).sum(1).mean(),purity=counts.max(1).sum()/counts.sum(),codes=test[:4,:3],meta=meta,counts=counts,n=n)
            for name in ['flat','repeat']:result['models'][k][name]=plan(g,obs,u,test,true,goal,oracle,name=='repeat')
        out.update(result)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,quiet=world(i,.25),loud=world(i,3)) for i in range(7600,7620)],default=lambda x:x.tolist(),allow_nan=False))
