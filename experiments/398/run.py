from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.recruit_v2 import fit,recruit,search,design
def run(seed):
    rng=np.random.default_rng(seed);n=10240
    state=rng.normal(size=(n,2));rho=np.array([.60,.85])
    for i in range(1,n):state[i]=rho*state[i-1]+np.sqrt(1-rho**2)*state[i]
    W=np.linalg.qr(rng.normal(size=(6,3)))[0]
    x=rng.normal(size=(n*16,6))
    y=((x@W)*np.repeat(np.column_stack([np.ones(n),state*[1.5,1]]),16,axis=0)).sum(1)+rng.normal(0,.05,len(x))
    base=x@fit(x[:16384],y[:16384])
    g=(x*(y-base)[:,None]).reshape(n,16,6).mean(1)
    g-=g[1024:2048].mean(0)
    m=g[1024:2047].T@g[1025:2048]
    first=np.linalg.eigh(m+m.T)[1][:,-1:]
    B,A,N=map(int,rng.permutation(3))
    onset=rng.integers(3072,5120,3);onset[N]=n
    lag=rng.integers(1,9,3)
    cmd=rng.normal(size=(n,4));noise=rng.normal(size=(n,3));epsilon=rng.normal(0,.05,(n,4))
    noise[onset[A]:,A]=state[onset[A]-lag[A]:n-lag[A],0]
    null=cmd[:,:3]*noise+epsilon[:,:3]
    noise[onset[B]:,B]=state[onset[B]-lag[B]:n-lag[B],1]
    Y=cmd[:,:3]*noise+epsilon[:,:3]
    old=cmd[:,3]*np.r_[0,state[:-1,0]]+epsilon[:,3]
    def oldinput(t):return design(g[t-1],cmd[t,3],first)
    tr=np.arange(2048,3072);test=np.arange(8208,n)
    w=fit(oldinput(tr),old[tr]);before=oldinput(test)@w
    U,checks=recruit(g,cmd,Y,first)
    nullU,checks0=recruit(g,cmd,null,first)
    big,checks1=recruit(g,cmd,Y,first,True)
    oldpred=design(g[test-1],cmd[test,3],U)@np.pad(w,(0,U.shape[1]-1))
    assert np.allclose(oldpred,before,atol=1e-10,rtol=0)
    mats=[U,first,big,np.eye(6),np.eye(2)]
    delays=[];out=[];weights=[];inputs=[]
    for k,u in enumerate(mats):
        z=g if k<4 else state
        d=[];pred=[];coeff=[];codes=[]
        for j in range(3):
            _,l,v=search(z,cmd[:,j],Y[:,j],np.arange(7168,8192),u,False)
            a=design(z[test-l],cmd[test,j],u)
            d.append(l);pred.append(a@v);coeff.append(v);codes.append(a)
        delays.append(d);out.append(np.column_stack(pred));weights.append(coeff);inputs.append(codes)
    pred=np.stack(out,1);loss=(pred-Y[test,None])**2;s=loss.mean(0)
    added=[c for c in checks if c[-1]]
    gates=[len(added)==1 and added[0][1]==B and onset[B]<added[0][0]<=8192,nullU.shape[1]==1,delays[0][B]==lag[B],s[0,B]<=.65*s[1,B],s[0,B]<=1.25*s[3,B]+.01,s[0,A]<=1.25*s[3,A]+.01,np.max(abs(oldpred-before))<=1e-10]
    def example(i):
        t=int(test[i]);sl=slice(16*(t-lag[B]),16*(t-lag[B]+1))
        return dict(t=t,x=x[sl],measured=y[sl],base=base[sl],cmd=cmd[t],truth=Y[t],pred=pred[i],old=oldpred[i],oldtarget=old[t],inputs=[[a[i] for a in row] for row in inputs])
    return dict(seed=seed,B=B,A=A,N=N,lag=lag,onset=onset,checks=checks,null=checks0,always=checks1,delays=delays,width=[u.shape[1] for u in mats],weights=weights,score=s,old=np.mean((oldpred-old[test])**2),examples=[example(i) for i in [0,100,500,loss[:,0,B].argmax()]],log=np.column_stack([Y[test],pred.reshape(len(test),-1),old[test],oldpred]),gates=gates,passes=bool(all(gates)),beats=bool(U.shape[1]+2<=big.shape[1] and s[0,B]<=1.25*s[2,B]+.01))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39800,39820)],default=lambda x:x.tolist(),allow_nan=False))
