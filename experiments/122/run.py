import numpy as np,json
from pathlib import Path
class Unit:
    def __init__(self,d):
        n=2**d;self.m=np.arange(n);self.logs=np.zeros(n);self.odds=np.zeros((n,n))
    def predict(self,x):
        w=np.exp(self.logs-self.logs.max());w/=w.sum()
        p=1/(1+np.exp(-np.clip(self.odds[self.m,np.asarray(x)[...,None]&self.m],-500,500)))
        return p@w,p[...,-1]
    def update(self,x,y):
        ids=x&self.m
        a=self.odds[self.m,ids]
        p=1/(1+np.exp(-np.clip(a,-500,500)))
        self.logs+=np.log(.15+.7*(p if y else 1-p))
        self.odds[self.m,ids]+=np.log(.85/.15)*(2*int(y)-1)
def run(seed):
    r=np.random.default_rng(seed);tone=r.permutation([0,1]*8)
    rule=int(r.choice([1,2,4,6,7,8,9,11,13,14]))
    order=r.permutation(16);delta=(order[None]-order[:,None])%16
    hold=np.isin(delta,r.choice(np.arange(1,16),4,replace=False))
    a,b=np.where(hold);truth=(rule>>(2*tone[a]+tone[b]))&1
    x=[int(r.integers(16))]
    for i in range(768):x.append(int(r.choice(np.flatnonzero(~hold[x[-1]]))))
    x=np.array(x);assert not hold[x[:-1],x[1:]].any()
    accent=(rule>>(2*tone[x[:-1]]+tone[x[1:]]))&1
    heard=tone[x]^(r.random(len(x))<.15);label=accent^(r.random(768)<.15)
    lower=Unit(4);upper=Unit(2);direct=Unit(8);given=Unit(2)
    majority=np.zeros(16);simple=np.full((4,2),.5)
    out=dict(seed=seed,rule=rule,tones=tone.tolist(),examples=[],checks=[])
    stream=[];codes=[]
    for i,u in enumerate(x):
        p=lower.predict(u)[0];c=int(p>.5);s=int(majority[u]>0);codes.append(c)
        if i:
            v=x[i-1];z=2*last+c;raw=16*v+u;real=2*tone[v]+tone[u];q=2*before+s
            dp,full=direct.predict(raw)
            preds=dict(repeat=upper.predict(z)[0],direct=dp,full=full,simple=simple[q,1]/simple[q].sum(),given=given.predict(real)[0])
            stream.append([(val-accent[i-1])**2 for val in preds.values()])
            if i<=8:out['examples'].append(dict(prev=int(v),now=int(u),p=p,code=z,reported=int(heard[i]),trueTone=int(tone[u]),forecasts=preds,trueAccent=int(accent[i-1]),heard=int(label[i-1])))
            y=label[i-1];upper.update(z,y);direct.update(raw,y);given.update(real,y);simple[q,y]+=1
        lower.update(u,heard[i]);majority[u]+=2*heard[i]-1
        last=c;before=s
        if i in [32,128,384,768]:
            prob=lower.predict(np.arange(16))[0];code=(prob>.5).astype(int);sc=(majority>0).astype(int)
            refit=Unit(2)
            for j in range(i):refit.update(2*code[x[j]]+code[x[j+1]],label[j])
            z=2*code[a]+code[b];q=2*sc[a]+sc[b]
            dp,full=direct.predict(16*a+b)
            val=dict(repeat=upper.predict(z)[0],direct=dp,full=full,simple=simple[q,1]/simple[q].sum(1),replay=refit.predict(z)[0],given=given.predict(2*tone[a]+tone[b])[0])
            obs=truth^(r.random(len(a))<.15)
            d=dict(time=i,accuracy=(code==tone).mean(),changed=int((code[x[:i+1]]!=codes).sum()),prob=prob.tolist(),majority=sc.tolist(),left=a.tolist(),right=b.tolist(),truth=truth.tolist(),heard=obs.tolist(),models={})
            for k,v in val.items():
                d['models'][k]=dict(error=((v-truth)**2).mean(),loss=-np.log2(np.where(obs,.15+.7*v,.85-.7*v)).mean(),outputs=v.tolist())
            out['checks'].append(d)
    out['stream']=dict(zip(preds,np.mean(stream,0)));out['final']={k:m['error'] for k,m in d['models'].items()}
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2400,2420)],default=lambda x:x.tolist()))
