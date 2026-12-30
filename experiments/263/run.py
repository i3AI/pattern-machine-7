from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
old=runpy.run_path(str(here.parent/'262/run.py'))
base=old['base'];one=old['one'];norm=old['norm'];joint=old['joint']
def population(B):
    A=B.mean(1);w=np.ones(len(B))/len(B)
    for _ in range(1000):w=w@A
    assert w.min()>0 and np.allclose(w@A,w,atol=1e-12,rtol=0)
    return w
def build(B,w,lamp,eps):
    n=len(B);V=B.mean(1)
    J=joint(B@V,lamp,V@V)
    def group(x):
        x=x.reshape(n,2,-1)
        return base['cluster'](abs(x[:,None]-x[None,:]).sum(-1).max(-1)*(.075/eps))
    M={'full':(J,2*n*n+n,[])}
    for k,g in [('joint',group(J)),('unchanged',group(J.sum(2)))]:
        U=one(g);s=w;ms=[g]
        if k=='joint':
            H=norm(U.T*s)@J.reshape(n,-1)
            M['direct']=(H[g].reshape(J.shape),H.size,[g])
        Q=[]
        for i in range(3):
            R=(s[:,None,None]*B/2).transpose(2,1,0)
            s1=R.sum((1,2));R/=s1[:,None,None]
            X=R@U
            if i:X=X.sum(1)
            z=base['cluster'](abs(X[:,None]-X[None,:]).reshape(n,n,-1).sum(-1)*(.075/eps))
            if i==1:
                z=np.unique(2*z+lamp,return_inverse=True)[1];light=lamp[np.unique(z,return_index=True)[1]]
            Z=one(z);L=norm(U.T*s)
            Q.append(np.stack([L@B[:,a]@Z for a in range(2)],axis=1) if i==0 else L@V@Z)
            U=Z;s=s1;ms.append(z)
        Q.append(norm(U.T*s)@V)
        M[k]=(joint(Q[0]@Q[1],light,Q[2]@Q[3])[g],sum(x.size for x in Q)+len(light),ms)
    return M
def read(J,p):
    q=(1-p)*J+p*J[:,:,::-1]
    return norm(q),q.sum(-1)
def run(seed,j,T):
    rng=np.random.default_rng([seed,j]);n=len(T);s=rng.permutation(n);T=T[s][:,:,s];V=T.mean(1)
    C,_=base['sample'](T,rng);B=base['estimate'](C)[0];w=population(T)
    lights=[(rng.permutation(n)<n//2).astype(int) for _ in range(4)]
    goals=np.array([rng.permutation(n)<n//2 for _ in range(16)]).T.astype(float)
    out={}
    for tag,P,u,tol in [('equality',T,w,1e-10),('population',T,w,.15),('learned',B,C.sum((1,2))/C.sum(),.15)]:
        M={};gap=0
        for i,l in enumerate(lights):
            A=build(P,u,l,tol);J=joint(T@V,l,V@V)
            gap=max(gap,float(abs(A['joint'][0]-A['direct'][0]).max()))
            if tag=='equality':assert gap<=1e-9 and abs(A['joint'][0]-J).max()<=1e-9
            for k,(F,cost,ms) in A.items():
                m=M.setdefault(k,dict(error=[],regret=[],entries=[],sizes=[],probs=[]))
                e=[];r=[]
                for p in [.1,.3]:
                    q,_=read(F,p);truth,pr=read(J,p);v=truth@goals;pred=q@goals
                    e.append((pr*((q-truth)**2).sum(-1)).sum(2).mean())
                    r.append(((np.maximum(v,1-v)-np.where(pred>=.5,v,1-v))*pr[:,:,:,None]).sum(2).mean())
                    if i==0:m['probs'].append(q[0])
                m['error'].append(e);m['regret'].append(r);m['entries'].append(cost+n*len(ms))
                m['sizes'].append([int(z.max()+1) for z in ms])
        for m in M.values():
            for key in ('error','regret','sizes','entries'):m[key]=np.mean(m[key],axis=0)
        def near(k):return all(np.all(M['joint'][v]<=M[k][v]+.002) for v in ['error','regret'])
        out[tag]=dict(models=M,gap=gap,near=bool(near('full')),passed=bool(near('full') and M['unchanged']['error'][0]-M['joint']['error'][0]>=.005),economy=bool(near('direct') and M['joint']['entries']<=.75*M['direct']['entries']))
    J=joint(T@V,lights[0],V@V)
    out.update(lamp=lights[0],goal=goals[:,0],truth=[read(J,p)[0][0] for p in [.1,.3]])
    return out
if __name__=='__main__':
    worlds=list(base['base']['worlds']())
    rows=[dict(seed=i,**{name:run(i,j,P) for j,(name,P,g) in enumerate(worlds)}) for i in range(16300,16320)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
