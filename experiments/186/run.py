from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'185/run.py'))
def cluster(D):
    D=D.copy();g=np.arange(len(D));np.fill_diagonal(D,np.inf)
    while D.min()<=.25:
        i,j=np.unravel_index(D.argmin(),D.shape)
        D[i]=np.maximum(D[i],D[j]);D[:,i]=D[i];D[j]=np.inf;D[:,j]=np.inf;g[g==j]=i
    return np.unique(g,return_inverse=True)[1]
def trans(c,u):
    n=c.max()+1;P=np.zeros((n,2,n));np.add.at(P,(c[:-1],u,c[1:]),1)
    s=P.sum(2,keepdims=True)
    return np.where(s>0,P/np.maximum(s,1),1/n)
def refine(P,lamp):
    m=lamp.astype(int);sizes=[len(np.unique(m))]
    while True:
        y=P@np.eye(m.max()+1)[m]
        d=np.abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2
        d[m[:,None]!=m[None,:]]=1
        m=cluster(d)
        if m.max()+1==sizes[-1]:return m,sizes
        sizes.append(m.max()+1)
def world(seed):
    r=np.random.default_rng(seed);true,phys,states=a['dynamics']()
    true[:,0]=np.eye(28)[phys]@np.eye(28)[phys].T/2;true[:,1]=a['dynamics']()[0][:,0]
    d=np.array([min(abs(i-j),8-abs(i-j))-1 for i,j in states])
    for k in range(4):assert np.allclose(np.ptp((true@np.eye(4)[d])[d==k],axis=0),0)
    S=r.choice([-1.,1.],size=(56,80));u=r.integers(2,size=8192);z=[r.integers(56)]
    cdf=true.cumsum(2)
    for b,h in zip(u,r.random(len(u))):z.append(int((cdf[z[-1],b]<h).sum()))
    z=np.array(z);ix=np.r_[z,np.repeat(np.arange(56),64)]
    X=r.normal(size=(len(ix),96));X[:,:80]=.25*X[:,:80]+S[ix];X[:,80:]*=3
    train=X[:len(z)];T=X[len(z):]
    g,_,info=a['unit'](train,u,True,1);H=np.eye(g.max()+1)[g]
    C=(H.T@train)/H.sum(0)[:,None];test=((C*C).sum(1)-2*T@C.T).argmin(1).reshape(56,64)
    c,_,upper=a['unit'](H,u,True,1);m=c[np.unique(g,return_index=True)[1]];assert np.array_equal(m[g],c)
    support=np.concatenate([r.choice(np.unique(phys[d==k]),2,replace=False) for k in range(4)])
    ids=np.arange(7)
    out=dict(seed=seed,states=states[:7],inputs=T.reshape(56,64,96)[ids,0],examples=[info['examples'],upper['examples']],support=support,models={})
    return out,true,phys,d,u,z,c,m[test],support
def score(out,true,phys,d,u,z,c,test,support,maps):
    goal=np.column_stack([np.eye(4)[d],np.eye(28)[phys]])
    v=goal
    for _ in range(6):opt=true@v;v=opt.max(1)
    out['optimal']=opt[:7,:,:4];out['target']=goal[:7,:4]
    for key,m in maps.items():
        stream,inp=(d[z],np.repeat(d[:,None],64,1)) if m is None else (m[c],m[test])
        P=trans(stream,u);n=len(P);freq=np.eye(n)[inp].mean(1)
        y=true@freq;w=freq.T/np.maximum(freq.sum(0)[:,None],1e-12)
        mean=np.einsum('ij,jab->iab',w,y)
        closure=(np.abs(y[:,None]-mean[None,:]).sum(-1).mean(-1)*freq).sum()/112
        H=np.eye(n)[stream];M=H*np.isin(phys[z],support)[:,None]
        reward=H.T@goal[z]/H.sum(0)[:,None]
        reward[:,:4]=np.where(M.sum(0)[:,None]>0,(M.T@goal[z,:4])/np.maximum(1,M.sum(0)[:,None]),.25)
        val=reward;actual=goal
        for _ in range(6):
            q=P@val;val=q.max(1);pi=freq@q.argmax(1);r=true@actual
            actual=(1-pi)*r[:,0]+pi*r[:,1]
        reg=v-actual
        out['models'][key]=dict(n=n,closure=closure,relative=reg[:,:4].mean(),absolute=reg[:,4:].mean(),actions=12*n,codes=inp[:7,0],q=q[:,:,:4],reward=reward[:,:4],bydistance=freq.T@np.eye(4)[d],P=P)
    return out
def run(seed):
    args=world(seed);out,true,phys,d,u,z,c,test,support=args
    lamp=(d[z]==0).astype(float);H=np.eye(c.max()+1)[c]
    rates=np.stack([H[:len(c)-j].T@lamp[j:]/np.maximum(H[:len(c)-j].sum(0),1) for j in range(7)],1)
    b=(rates[:,0]>=.5).astype(int);m,out['sizes']=refine(trans(c,u),b)
    direct=cluster(np.abs(rates[:,None]-rates[None,:]).max(-1))
    return score(*args,dict(lamp=b,full=np.arange(len(H.T)),direct=direct,refined=m,distance=None))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8800,8820)],default=lambda x:x.tolist(),allow_nan=False))
