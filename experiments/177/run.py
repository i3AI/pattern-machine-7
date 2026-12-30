from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'176/run.py'))
group,plan=a['group'],a['plan']
def fit(stats):
    models=[]
    for A,B in stats:
        n=A[-1,-1];x=A[-1,:-1]/n;y=B[-1]/n
        W=np.linalg.solve(A[:-1,:-1]-n*np.outer(x,x)+100*np.eye(96),B[:-1]-n*np.outer(x,y))
        models.append((W,y-x@W))
    full=sum(t[0] for t in stats);n=full[-1,-1];mean=full[-1,:-1]/n
    return np.hstack([v[0] for v in models]),np.hstack([v[1] for v in models]),mean,np.sqrt(np.diag(full)[:-1]/n-mean**2)
def encode(X,model,raw=False,old=None):
    W,b,mu,sd=model;Y=(X-mu)/sd if raw else (X@W+b)/np.tile(sd,2)
    if old is None:
        g,meta=group(Y,len(Y));H=np.eye(g.max()+1)[g]
        means=(H.T@Y)/H.sum(0)[:,None]
        m=group(means,len(means))[0]
        old=(meta['centers'],m)
    else:
        centers,m=old;g=(Y@centers.T).argmax(1)
    return m[g],old
def run(seed):
    N=64;K=32
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(64,80));u=r.integers(2,size=16384);z=[r.integers(64)]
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
    stats=[(np.zeros((97,97)),np.zeros((97,96))) for b in range(2)]
    T=X[len(z):];out['snap']=[];out['loss']=[];old=None;obs=X[1:len(z),channels]*sign
    for end in range(1024,16385,1024):
        ids=np.arange(end-1024,end);start=end-1024
        pred=np.zeros((1024,96)) if start==0 else (X[ids]@model[0]+model[1]).reshape(1024,2,96)[np.arange(1024),u[ids]]
        loss=(pred-X[ids+1])**2
        out['loss'].append([loss[:,:80].mean(),loss[:,80:].mean()])
        for b in range(2):
            sub=ids[u[ids]==b];aug=np.c_[X[sub],np.ones(len(sub))]
            stats[b][0][:]+=aug.T@aug;stats[b][1][:]+=aug.T@X[sub+1]
        model=fit(stats)
        if end not in [1024,4096,8192,16384]:continue
        snap=dict(end=end,models={},examples=[])
        for b in range(2):
            j=np.where(u[ids]==b)[0][0];snap['examples'].append(dict(input=X[start+j],output=pred[j],observed=X[start+j+1]))
        for k in ['short','window','full','raw','fixed','given']:
            length=min(end,dict(short=1024,full=end).get(k,4096));lo=end-length;train=X[lo:end+1]
            if k=='given':
                g=z[lo:end+1]%32;test=index[len(z):]%32;provisional=32
            else:
                if k=='fixed':
                    if old is None:fixed=model
                    g,old=encode(train,fixed,old=old);provisional=len(old[0])
                else:
                    g,encoder=encode(train,model,k=='raw');provisional=len(encoder[0])
                g=np.unique(g,return_inverse=True)[1];H=np.eye(g.max()+1)[g];centers=(H.T@train)/H.sum(0)[:,None]
                test=((centers*centers).sum(1)-2*T@centers.T).argmin(1)
            test=test.reshape(64,64);n=g.max()+1
            counts=np.bincount(test.ravel()*32+index[len(z):]%32,minlength=n*32).reshape(n,32)
            result=plan(g,obs[lo:end],u[lo:end],test,true,goal,oracle,True,test)
            snap['models'][k]=dict(purity=counts.max(1).sum()/counts.sum(),agreement=(np.eye(n)[test].mean(1)**2).sum(1).mean(),n=n,provisional=provisional,codes=test[:4,:3],length=length,**result)
        out['snap'].append(snap)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(7900,7920)],default=lambda x:x.tolist(),allow_nan=False))
