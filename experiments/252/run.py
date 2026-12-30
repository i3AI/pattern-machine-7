from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
src=runpy.run_path(str(here.parent/'233/run.py'))
def ward(B,w):
    n=len(w);m=np.arange(n);x=B.reshape(n,-1).copy();w=w.copy().astype(float)
    while len(w)>4:
        d=((x[:,None]-x)**2).sum(-1)/(1/w[:,None]+1/w);np.fill_diagonal(d,np.inf)
        i,j=sorted(np.unravel_index(d.argmin(),d.shape))
        x[i]=(x[i]*w[i]+x[j]*w[j])/(w[i]+w[j]);w[i]+=w[j]
        x=np.delete(x,j,0);w=np.delete(w,j)
        m[m==j]=i;m[m>j]-=1
    return m
def run(seed,j,P):
    rng=np.random.default_rng([seed,j]);n=len(P);s=rng.permutation(n);P=P[s][:,:,s]
    C,_=src['sample'](P,rng);B=src['estimate'](C)[0];w=C.sum((1,2));assert w.min()>0
    prior=w/w.sum();g=ward(B,w);maps=[g,rng.permutation(g)]
    H=np.eye(4)[maps];W=H.transpose(0,2,1)*prior;W/=W.sum(2,keepdims=True)
    G=(W@B.reshape(n,-1)).reshape(2,4,2,n)
    names=['current','previous','full','sparse','feedback','random']
    x=rng.integers(n);N=3072;err=np.empty((N,6));hits=err.copy();calls=np.zeros(6);zeros=calls.copy();cases=[]
    for i in range(N):
        k=[2,8,2][i//1024];a=rng.integers(2)
        b=rng.choice(n-1,k-1,replace=False);b+=b>=x;b=rng.permutation(np.r_[x,b])
        p=np.tile(prior[b],(6,1))
        if i:
            T=B[last,action][:,b]
            p[1:3]=post[[0,2]]@T
            p[3]=sparse@T[ix]
            p[4:]=(mass[:,None,:]@G[:,:,action][:,:,b])[:,0]
            calls+=np.array([0,len(last),len(last),2,4,4])*k
        miss=p.sum(1)==0;zeros+=miss;p[miss]=prior[b];post=p/p.sum(1,keepdims=True)
        q=post@B[b,a];y=rng.choice(n,p=P[x,a])
        err[i]=(q*q).sum(1)+1-2*q[:,y];hits[i]=b[post.argmax(1)]==x
        if i in [1,511,1024,1025,1536,2048,2049] or (i>=1024 and i<2048 and hits[i,2]>hits[i,4] and not any(c.get('failure') for c in cases)):
            cases.append(dict(t=i+1,b=b,x=x,a=a,y=y,q=q,p=post,failure=bool(hits[i,2]>hits[i,4] and k==8)))
        ix=np.argsort(-post[3],kind='stable')[:2];sparse=post[3,ix];sparse/=sparse.sum()
        mass=(post[4:,None]@H[:,b])[:,0];last=b;action=a;x=y
    E=err.reshape(3,1024,6).mean(1).T;acc=hits.reshape(3,1024,6).mean(1).T
    useful=E[4,1]<=min(.9*E[0,1],.95*E[5,1]) and max((E[4]-E[2])[[0,2]])<=.02
    win=useful and E[4,1]<=.95*min(E[1,1],E[3,1])
    assert np.allclose(q.sum(1),1)
    return dict(groups=g,names=names,cases=cases,loss=E,hits=acc,lookups=calls/N,zero=zeros,useful=bool(useful),win=bool(win))
if __name__=='__main__':
    worlds=list(src['base']['worlds']())
    rows=[dict(seed=i,**{name:run(i,j,P) for j,(name,P,g) in enumerate(worlds)}) for i in range(15200,15220)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
