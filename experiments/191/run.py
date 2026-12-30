from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'190/run.py'));b=base['b'];a=base['a']
trans=a['trans'];ids=[0,1,6,12,18,24,48]
def encode(r,z):
    S=r.choice([-1.,1.],size=(72,80));ix=np.r_[z,np.repeat(np.arange(72),64)]
    X=r.normal(0,.25,(len(ix),80));X+=S[ix];example=X[len(z)::64][ids].copy()
    X/=np.linalg.norm(X,axis=1)[:,None];C=np.empty((128,80));n=0
    for x in X[:4096]:
        if n<128 and (not n or (C[:n]@x).max()<.6):C[n]=x;n+=1
    g=(X@C[:n].T).argmax(1)
    return g[:len(z)],g[len(z):].reshape(72,64),example
def score(out,true,phys,d,u,z,c,test,support,maps):
    goal=np.column_stack([np.eye(4)[d],np.eye(12)[phys]])
    v=goal
    for _ in range(6):opt=true@v;v=opt.max(1)
    out['optimal']=opt[ids,:,:4];out['target']=goal[ids,:4]
    for key,m in maps.items():
        stream,inp=(d[z],np.repeat(d[:,None],64,1)) if m is None else (m[c],m[test])
        P=trans(stream,u);n=len(P);freq=np.eye(n)[inp].mean(1)
        y=true@freq;w=freq.T/np.maximum(freq.sum(0)[:,None],1e-12)
        mean=np.einsum('ij,jab->iab',w,y)
        closure=(np.abs(y[:,None]-mean[None,:]).sum(-1).mean(-1)*freq).sum()/144
        H=np.eye(n)[stream];M=H*np.isin(phys[z],support)[:,None]
        reward=H.T@goal[z]/H.sum(0)[:,None]
        reward[:,:4]=np.where(M.sum(0)[:,None]>0,(M.T@goal[z,:4])/np.maximum(1,M.sum(0)[:,None]),.25)
        val=reward;actual=goal
        for _ in range(6):
            q=P@val;val=q.max(1);pi=freq@q.argmax(1);r=true@actual
            actual=(1-pi)*r[:,0]+pi*r[:,1]
        reg=v-actual
        out['models'][key]=dict(n=n,closure=closure,relative=reg[:,:4].mean(),absolute=reg[:,4:].mean(),actions=12*n,codes=inp[ids,0],q=q[:,:,:4],reward=reward[:,:4],bydistance=freq.T@np.eye(4)[d],P=P)
    return out
def dynamics():
    states=[(k,j,i) for j in range(3) for k in range(4) for i in range(6)]
    P=np.zeros((72,2,72))
    for i,(k,j,h) in enumerate(states):
        for button in range(2):
            for e,prob in enumerate([.8,.2]):
                x=k+(-1 if button^e else 1);dest=((j+1)%3*4+x)*6 if 0<=x<4 else i//6*6
                P[i,button,dest:dest+6]+=prob/6
    return P,np.arange(72)//6,states,np.arange(72)//6%4
def direct(P,peak=False):
    i=np.arange(len(P));y=6*(P.max(-1) if peak else P[i,:,i])
    m=b['cluster'](abs(y[:,None]-y[None,:]).max(-1))
    while True:
        y=P@np.eye(m.max()+1)[m]
        d=np.abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2
        d[m[:,None]!=m[None,:]]=1
        g=b['cluster'](d)
        if g.max()==m.max():return g
        m=g
def run(seed):
    r=np.random.default_rng(seed);true,phys,states,d=dynamics()
    u=r.integers(2,size=131072);z=np.empty(len(u)+1,int);z[0]=r.integers(72)
    cdf=true.cumsum(2)
    for j,(button,h) in enumerate(zip(u,r.random(len(u)))):z[j+1]=cdf[z[j],button].searchsorted(h)
    c,test,X=encode(r,z);once,(name,parallel),s1=base['choose'](c,u);upper,_,s2=base['choose'](once[c],u)
    twice=upper[once];k=3*len(u)//4;P=a['trans'](c[:k+1],u[:k])
    support=np.concatenate([r.choice(np.unique(phys[d==t]),2,replace=False) for t in range(4)])
    def correct(m,x):return bool((m[test]==m[test[:,:1]]).all() and b['same'](m[test[:,0]],x))
    out=dict(seed=seed,states=[states[i] for i in ids],models={},support=support,selection=[s1,s2],inputs=X,correct=[correct(once,phys),correct(twice,d)],exact=[len(np.unique(m)) for m in [b['unit'](true)[0],direct(true),direct(true,True)]])
    return score(out,true,phys,d,u,z,c,test,support,dict(raw=np.arange(c.max()+1),once=once,twice=twice,parallel=parallel,scaled=direct(P),peak=direct(P,True),stock=None))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9300,9320)],default=lambda x:x.tolist(),allow_nan=False))
