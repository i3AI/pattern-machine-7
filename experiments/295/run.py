from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
worlds=runpy.run_path(str(here.parent/'290/run.py'))['worlds']
def run(seed,w,P):
    rng=np.random.default_rng([seed,w]);n=len(P);m=n//4
    sensor=rng.permutation(n)%4;ids=np.argsort(sensor).reshape(4,m)
    N=4096;L=2048;a=rng.integers(2,size=N+L);x=np.empty(len(a)+1,int)
    x[0]=rng.integers(n);cdf=P.cumsum(2);cdf[:,:,-1]=1
    for i,r in enumerate(rng.random(len(a))):x[i+1]=(cdf[x[i],a[i]]<=r).sum()
    z=sensor[x]
    T=P[ids[:,:,None,None,None],np.arange(2)[None,None,:,None,None],ids[None,None,None,:,:]].transpose(0,2,3,1,4)
    O=T.sum(-1).transpose(0,1,3,2);assert np.allclose(O.sum(-1),1)
    full=np.empty((N+1,m));full[0]=1/m
    for i in range(N):
        prior=full[i]@T[z[i],a[i],z[i+1]]
        full[i+1]=prior/prior.sum()
    B=np.linalg.qr(np.eye(m)[:,:-1]-1/m)[0]
    budgets=[0,1,2,4,8,m-1];mu=[];projection=[];basis=[]
    for j in range(4):
        Y=full[:N][z[:N]==j]
        if not len(Y):Y=np.full((1,m),1/m)
        center=Y.mean(0);mu.append(center)
        U=(Y-center)@B
        V=B@np.linalg.eigh(U.T@U)[1][:,::-1];basis.append(V)
        projection.append([V[:,:k]@V[:,:k].T for k in budgets])
    mu=np.array(mu);projection=np.array(projection);b=len(budgets)
    def project(Y,j):
        d=np.broadcast_to(Y-mu[j],(b,m))
        A=(mu[j]+np.einsum('bi,bij->bj',d,projection[j])).clip(min=0)
        return A/A.sum(1,keepdims=True)
    p=full[N];q=project(p,z[N]);results=[];err=[];impossible=[];events=[];examples=[]
    for i in range(N,N+L):
        j=z[i];u=a[i];h=z[i+1];v=project(p,j)
        beliefs=np.vstack((p,v,q));pred=beliefs@O[j,u]
        if i-N in [0,32,128,512,1024,2047]:
            results.append(pred);examples.append(dict(time=i-N,reading=j,button=u,actual=h,full=p,private=v[2],loop=q[2],code=(p-mu[j])@basis[j][:,:2]))
        err.append(((pred-np.eye(4)[h])**2).sum(1))
        events.append(((pred-pred[0])**2).sum(1))
        post=p@T[j,u,h];p=post/post.sum()
        post=q@T[j,u,h];s=post.sum(1);bad=s<=0
        impossible.append(bad);post[bad]=mu[h]
        q=project(post/post.sum(1,keepdims=True),h)
    models={};loss=np.mean(err,0);gap=np.mean(events,0);miss=np.sum(impossible,0)
    for i,k in enumerate(['full']+[t+str(j) for t in ['private','loop'] for j in [0,1,2,4,8,'all']]):
        models[k]=dict(loss=loss[i],gap=gap[i],pred=np.array(results)[:,i],miss=0 if i<=b else miss[i-b-1],passed=gap[i]<=.005 and (i<=b or miss[i-b-1]==0))
    assert max(models[t+'all']['gap'] for t in ['private','loop'])<1e-9
    return dict(models=models,examples=examples,dim=m-1)
if __name__=='__main__':
    rows=[dict(seed=i,**{name:run(i,w,P) for w,(name,P,g) in enumerate(worlds)}) for i in range(29500,29520)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
