import json,numpy as np
from pathlib import Path
def sig(x):return 1/(1+np.exp(-np.clip(x,-25,25)))
def run(seed):
    rng=np.random.default_rng(seed)
    props=rng.permutation(np.arange(32)%4)[:,None]>>np.arange(2)&1
    choices=rng.permutation(1024);probe=np.arange(6144)%8==7
    code=np.where(probe,rng.choice(choices[:256],6144),rng.choice(choices[256:],6144))
    assert not set(code[probe])&set(code[~probe])
    ids=np.stack([code//32,code%32],1)
    task=np.array([0,1,0]).repeat(2048)
    local=props[ids]
    target=(local[:,0]^local[:,1])[np.arange(len(code)),task]
    lights=local^(rng.random(local.shape)<.05)
    y=target^(rng.random(len(code))<.05)
    V=rng.normal(0,.25,(2,32,4));H=rng.normal(0,.25,(2,4))
    def trial(y,truth):
        table=np.ones((32,2,2))*.5;upper=np.ones((2,4,2))*.5;raw=np.zeros((1024,2))
        v=V.copy();h=H.copy();weight=np.ones((2,2))*.5;pred=[];pref=[];examples=[]
        for t,(i,j) in enumerate(ids):
            c=table[ids[t]];p=c[:,:,1]/c.sum(2);bits=(p>.5).astype(int)
            z=2*bits[0]+bits[1];u=upper[[0,1],z]
            q=u[:,1]/u.sum(1);rule=p[0]+p[1]-2*p[0]*p[1]
            branches=np.stack([q,rule])
            a=v[0,i].copy();b=v[1,j].copy()
            bil=sig(a@b);heads=sig(np.stack([a,b])@h.T)
            pair=(raw[code[t],1]+.5)/(raw[code[t]].sum()+1)
            row=[weight[0]@q,q[0],q.mean(),pair,bil,weight[1]@rule]
            pred.append(row);pref.append(weight[0,0])
            if t%2048<32 or t%2048>=2040:
                examples.append(dict(t=t,ids=[int(i),int(j)],local=p.round(4).tolist(),heads=heads.round(4).tolist(),lights=lights[t].tolist(),branches=branches.round(4).tolist(),weights=weight[:,0].round(4).tolist(),out=np.round(row,4).tolist(),answer=int(y[t]),probe=bool(probe[t])))
            if probe[t]:continue
            obs=y[t]
            weight*=branches if obs else 1-branches
            weight=.005+.99*weight/weight.sum(1,keepdims=True)
            upper[[0,1],z,obs]+=1
            raw[code[t]]*=.98;raw[code[t],obs]+=1
            for color,labels in zip(ids[t],lights[t]):table[color,[0,1],labels]+=1
            e=lights[t]-heads;da,db=e@h
            h+=.3*(e.T@np.stack([a,b])-.001*h)
            v[0,i]+=.3*((obs-bil)*b+da-.001*a)
            v[1,j]+=.3*((obs-bil)*a+db-.001*b)
        pred=np.array(pred);pref=np.array(pref)
        good=(pred>=.5)==y[:,None];clean=(pred>=.5)==truth[:,None]
        loss=-np.log2(np.where(y[:,None],pred,1-pred).clip(1e-12))
        phases=[]
        for j in range(3):
            start=2048*j;end=start+2048
            ix=np.arange(end-512,end);test=ix[probe[ix]]
            w=pref[start:end] if j!=1 else 1-pref[start:end]
            lag=int(np.flatnonzero(np.r_[w>=.9,True])[0])
            phases.append(dict(lag=lag,acc=good[test].mean(0).tolist(),clean=clean[test].mean(0).tolist(),
                early=good[start:start+32].mean(0).tolist(),earlyLoss=loss[start:start+32].mean(0).tolist(),
                loss=loss[test].mean(0).tolist(),allLoss=loss[ix].mean(0).tolist(),
                curve=w.reshape(-1,16).mean(1).round(5).tolist()))
        return dict(phases=phases,examples=examples,accuracy=good.mean(0).tolist())
    noise=rng.integers(2,size=len(code))
    return dict(seed=seed,signal=trial(y,target),control=trial(noise,noise))
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1640,1660)]))
