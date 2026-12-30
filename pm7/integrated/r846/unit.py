import numpy as np
def describe(W,x,m):
    z=np.where(m,2*x-1,0.)
    pair=m[:,:,1:]&m[:,:,:-1]
    votes=(z[:,:,1:]*z[:,:,:-1]).sum(3)/np.maximum(pair.sum(3),1)
    q=np.concatenate([z[:,:,-2]/2,z[:,:,-1]/2,np.ones((*x.shape[:2],1))],2)
    fast=np.clip(np.einsum('bpi,kji->bpkj',q,W)*2,-1,1)
    feat=np.concatenate([z[:,:,-1],fast.reshape(*x.shape[:2],24),q[:,:,-1:]],2)
    return feat,votes,z.mean(2)
def route(a):
    x=a.reshape(len(a)*2,-1)
    c=x[:2].copy()
    for b in x[2:3072]:
        i=((c-b)**2).sum(1).argmin()
        c[i]+=.05*(b-c[i])
    return ((x[:,None]-c)**2).sum(2).argmin(1).reshape(-1,2),c
def solve(f,y,m):
    weights=[]
    for j,h in enumerate(m.T):
        u=f[h];v=y[h,j]
        weights.append(np.linalg.solve(u.T@u+np.eye(f.shape[1])*.01*max(1,len(u)),u.T@v))
    return np.stack(weights)
def design(feat,vote,local,sens,rules):
    a=feat.reshape(len(feat),-1)
    flat=np.concatenate([a,a*vote[:,0,None],a*vote[:,1,None]],1)
    return [(feat,local,2),(feat,sens,2),(a[:,None],(local@np.array([2,1]))[:,None],4),
        (flat[:,None],np.zeros((len(a),1),int),1),(feat,rules,2),(feat[:,:,[*range(12),36]],local,2)]
def learn(W,x,m,rules):
    feat,votes,surface=describe(W,x[:,:,:5],m[:,:,:5])
    vote=votes.mean(2)
    local,center=route(vote)
    sens,sc=route(surface)
    out=[];saved={}
    for i,(f,g,n) in enumerate(design(feat,vote,local,sens,rules)):
        t=f.shape[1]
        f=f.reshape(-1,f.shape[-1]);g=g.ravel()
        preds=[]
        for j,(a,b,h) in enumerate([(0,1536,5),(1536,1632,7)]):
            u=f[a*t:b*t];k=g[a*t:b*t]
            y=(x[a:b,:,h]*2-1).reshape(len(k),-1)
            visible=m[a:b,:,h].reshape(y.shape)
            p=np.zeros((len(f)-1632*t,y.shape[1]))
            for l in range(n):
                train=k==l
                if not train.any():train=np.ones(len(k),bool)
                w=solve(u[train],y[train],visible[train])
                saved[f'w{i}_{j}_{l}']=w
                test=g[1632*t:]==l
                p[test]=f[1632*t:][test]@w.T
            preds.append(np.clip(.5+p.reshape(-1,2,12)/2,0,1))
        out.append(np.stack(preds,1))
    return dict(P=np.stack(out,2),votes=votes,feat=feat,local=local,sens=sens,center=center,sc=sc,**saved)

