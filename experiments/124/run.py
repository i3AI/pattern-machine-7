import json,numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'123'))
from run import groups,prob,pool
def collapse(S,c,n):
    return np.bincount((n*c[:,None]+c).ravel(),weights=S.ravel(),minlength=n*n).reshape(n,n)
def predict(S,N):
    g=groups(S,N)
    return prob(pool(S,g,g))[g[:,None],g],g
def run(seed):
    rng=np.random.default_rng(seed);t=rng.permutation([0,0,1,1])
    while True:
        f=rng.permutation([0,1]*4)
        if all((f!=f[np.arange(8)^k]).any() for k in [1,2,4]):break
    order=rng.permutation(8);hold=np.isin((order[None]-order[:,None])%8,rng.choice(np.arange(1,8),2,replace=False))
    z=[int(rng.integers(8))]
    for _ in range(128):z.append(int(rng.choice(np.flatnonzero(~hold[z[-1]]))))
    z=np.array(z);bits=np.array([4,2,1]);true=(z[:,None]&bits>0).astype(int)
    keys=np.array([np.where(t==k)[0] for k in range(2)])[true,rng.integers(2,size=true.shape)]
    raw=keys@np.array([16,4,1]);triples=np.indices((4,4,4)).reshape(3,-1).T
    real=t[triples]@bits;assert (real[raw]==z).all()
    a,b=np.where(hold[real[:,None],real]);truth=f[real[a]]^f[real[b]]
    assert len(a)==1024 and not hold[z[:-1],z[1:]].any()
    S,N=np.zeros((2,4,4));A,B=np.zeros((2,8,8));C,D=np.zeros((2,8,8));E,F=np.zeros((2,64,64))
    g=np.zeros(4,int);last=None;sent=[];live=[];checks=[];drums=[];bells=[];par=np.arange(8).astype(int);par=(par^par>>1^par>>2)&1
    for j,row in enumerate(keys):
        word=0
        for u in row:
            word=2*word+g[u]
            if last is not None:
                y=t[last]^t[u];reading=y^(rng.random()<.15)
                drums.append(dict(left=last,right=u,forecast=prob(pool(S,g,g))[g[last],g[u]],truth=y,reading=reading))
                S[last,u]+=2*reading-1;N[last,u]+=1
                h=groups(S,N);g=1-h if (h!=g).sum()>2 else h
            last=u
        sent.append(word)
        if not j:continue
        c=g[triples]@bits
        def models():
            return dict(repeat=predict(A,B),counts=(prob(A),np.arange(8)),raw=predict(E,F),given=predict(C,D),recode=predict(collapse(E,c,8),collapse(F,c,8)),parity=(prob(pool(A,par,par))[par[:,None],par],par))
        y=f[z[j-1]]^f[z[j]];reading=y^(rng.random()<.15)
        ij=dict(raw=raw,given=z,recode=c[raw])
        ps={k:p[tuple(ij.get(k,sent)[j-1:j+1])] for k,(p,h) in models().items()}
        live.append([(p-y)**2 for p in ps.values()]);bells.append(dict(forecasts=ps,truth=y,reading=reading))
        for s,n,w in [(A,B,sent),(C,D,z),(E,F,raw)]:
            pair=tuple(w[j-1:j+1]);s[pair]+=2*reading-1;n[pair]+=1
        if j in [16,64,128]:
            ms={}
            for k,(p,h) in models().items():
                m=dict(raw=np.arange(64),given=real).get(k,c)
                val=p[m[a],m[b]]
                ms[k]=dict(outputs=val,error=((val-truth)**2).mean(),groups=h)
            checks.append(dict(time=j,models=ms,code=g,changed=int((c[raw[:j+1]]!=sent).sum()),agreement=max((t==g).mean(),(t!=g).mean()),lower=prob(pool(S,g,g))[g[:,None],g]))
    return dict(seed=seed,classes=t,families=f,keys=keys,sent=sent,drums=drums,bells=bells,a=a,b=b,truth=truth,checks=checks,stream=dict(zip(ps,np.mean(live,0))),final={k:m['error'] for k,m in ms.items()})
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2600,2620)],default=lambda a:a.tolist()))
