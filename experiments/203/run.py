from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'190/run.py'));identity=a['identity']
def norm(T):return T/np.maximum(1,T.sum(-1,keepdims=True))
def run(seed):
    r=np.random.default_rng(seed);n=65536;perm=r.permutation(40);cat=np.argsort(perm)//8
    u=r.integers(2,size=(n//3+3,3));c=r.integers(2,size=len(u));y=c^u[:,0]^u[:,1]^(r.random(len(u))<.1)
    categories=np.stack([c,np.full(len(c),2),3+y],1).ravel()
    z=perm[8*categories+r.integers(8,size=len(categories))];j=r.integers(3)
    z=z[j:j+n+1];u=u.ravel()[j:j+n];v=2*u[:-1]+u[1:]
    def count(h,b,k):
        T=np.zeros((40,k,40));np.add.at(T,(z[:-h],b,z[h:]),1);return T
    T=count(1,u,2);B=count(2,v,4);one=identity(norm(T));pair=identity(norm(B));H=np.eye(one.max()+1)[one]
    rep=identity(norm(np.stack([H.T@t@H for t in B.transpose(1,0,2)],1)))[one]
    avg=identity(norm(B.reshape(40,2,2,40).sum(2)));joint=identity(np.concatenate([norm(T),norm(B)],1))
    P=norm(T);composition=np.stack([P[:,i]@P[:,j] for i in range(2) for j in range(2)],1)
    S=np.eye(5)[cat].T/8;lamp=(cat==4).astype(float)
    E=np.stack([S[2],S[2],(S[3]+S[4])/2,(S[0]+S[1])/2,(S[0]+S[1])/2])[cat]
    E=np.stack([E,E],1);D=np.zeros((40,4,40))
    for i,b in enumerate(cat):
        for k in range(4):
            bit=(b%2)^(k//2)^(k%2)
            D[i,k]=.9*S[3+bit]+.1*S[4-bit] if b<2 else (S[0]+S[1])/2 if b==2 else S[2]
    ids=perm[:16];out=dict(seed=seed,cues=ids,cat=cat,truth=(D@lamp)[ids],models={},stream=z[:24],buttons=u[:23])
    for k,m in dict(one=one,average=avg,pair=pair,repeat=rep,joint=joint,raw=np.arange(40),compose=np.arange(40),exactOne=identity(E),exactPair=identity(D)).items():
        H=np.eye(m.max()+1)[m];F=norm(np.stack([H.T@t for t in (D if k.startswith('exact') else B).transpose(1,0,2)],1))
        if k=='compose':F=composition
        q=(F@lamp)[m[ids]];truth=out['truth'];results=[]
        for target in (0,1):
            pred=q if target else 1-q;actual=truth if target else 1-truth
            for button in (0,1):
                choice=pred[:,button::2].argmax(1);results.extend(actual[np.arange(16),2*choice+button])
        out['models'][k]=dict(n=len(F),success=np.mean(results),regret=.9-np.mean(results),error=abs(q-truth).mean(),mapping=m,q=q,mixed=bool(set(m[ids[:8]])&set(m[ids[8:]])))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10500,10520)],default=lambda x:x.tolist(),allow_nan=False))
