from pathlib import Path
import numpy as np,json,runpy,itertools
here=Path(__file__).resolve().parent
worlds=runpy.run_path(str(here.parent/'290/run.py'))['worlds']
def basis(X,t):
    u,s,_=np.linalg.svd(X,full_matrices=False)
    return u[:,s>t]
def close(X,ops,t):
    B=basis(X,t);tr=[B.shape[1]-1]
    while True:
        Y=np.hstack([A@B for A in ops])
        C=basis(np.hstack([B,Y]),t)
        tr.append(C.shape[1]-1)
        if tr[-1]==tr[-2]:return B,tr,np.max(abs(Y-B@(B.T@Y)))
        assert tr[-1]>tr[-2];B=C
def run(seed,w,P):
    n=len(P);sensor=np.random.default_rng([seed,w]).permutation(n)%4;S=np.eye(4)[sensor]
    acts=list(P.transpose(1,0,2))
    obs=[A*S[:,j] for A in acts for j in range(4)]
    one=(P@S).reshape(n,8);X=np.column_stack([np.ones(n),one])
    joints=np.hstack([A@one for A in obs])
    assert np.allclose(joints.reshape(n,2,4,2,4).sum(-1),one.reshape(n,2,4,1))
    def witness(B):
        R=joints-B@(B.T@joints)
        if abs(R).max()<1e-8:return None
        j=np.linalg.norm(R,axis=0).argmax()
        v=R[:,j];prior=np.stack([v.clip(min=0),(-v).clip(min=0)])
        prior/=prior.sum(1,keepdims=True)
        same=prior@one;val=prior@joints[:,j]
        assert abs(same[0]-same[1]).max()<1e-8 and np.max(np.abs((prior[0]-prior[1])@B))<1e-8
        a,y,b,z=np.unravel_index(j,(2,4,2,4))
        den=same[:,4*a+y]
        assert den.min()>0
        return dict(q=[a,y,b,z],prior=prior,same=same.reshape(2,2,4),joint=val,conditional=val/den,gap=val[0]-val[1])
    W=witness(basis(X,1e-10));models={}
    for name,ops in [('actions',acts),('observe',obs)]:
        B,tr,error=close(X,ops,1e-10)
        tests=[close(X,ops,t)[1] for t in [1e-8,1e-12]]
        models[name]=dict(trace=tr,residual=error,dims=tr[-1],share=tr[-1]/(n-1),checks=tests,stable=all(t==tr for t in tests),example=witness(B))
    assert models['observe']['example'] is None
    return dict(n=n,sensor=sensor,models=models,example=W,large=models['observe']['share']>=.8,miss=W is not None and W['gap']>=.05,extra=models['observe']['dims']>models['actions']['dims'])
if __name__=='__main__':
    rows=[dict(seed=i,**{name:run(i,w,P) for w,(name,P,g) in enumerate(worlds)}) for i in range(29400,29420)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
