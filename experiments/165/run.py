from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'163/run.py'))
prob,pool,compress,cluster=[a[k] for k in ['prob','pool','compress','cluster']]
def learn(c,mode):
    group=np.arange(64);bit=np.zeros(64,int);out=[]
    for h in range(6):
        n=len(c);flip=np.zeros(n,int)
        if mode=='each' or (mode=='once' and h==0):
            flip=(c[:,0].argmax(1)>c[:,1].argmax(1)).astype(int)
        c=c[np.arange(n)[:,None],np.arange(2)[None,:]^flip[:,None]]
        bit=bit^flip[group]
        g=np.arange(n) if mode in ['raw','oracle'] else cluster(prob(c).reshape(n,-1))
        before=group;group=g[group]
        out.append((before,group,bit))
        c=compress(pool(c,g),g)
    return out
def plan(c,maps,true,goals,fee,j):
    v=actual=goals;steps=[]
    for before,g,bit in maps:
        buttons=np.arange(2)[None,:]^bit[:,None]
        aligned=c[np.arange(64)[:,None],buttons]
        p=prob(pool(compress(aligned,before),g))
        weight=aligned.sum(2);fees=pool((weight*buttons)[:,:,None],g)[:,:,0]*fee/np.maximum(1,pool(weight[:,:,None],g)[:,:,0])
        q=(v@p.reshape(-1,v.shape[1]).T).reshape(len(v),-1,2)-fees
        act=q.argmax(2);v=q.max(2)
        real=(actual@true.reshape(-1,64).T).reshape(len(v),64,2)-fee*np.arange(2)
        actual=np.take_along_axis(real,(act[:,g]^bit)[:,:,None],axis=2)[:,:,0]
        full=compress(true[np.arange(64)[:,None],buttons],before)
        closure=max(np.abs(full[g==i,None]-full[g==i][None]).sum(3).max()/2 for i in range(len(p)))
        gap=fee*max(int(np.ptp(bit[g==i])) for i in range(len(p)))
        steps.append(dict(groups=len(p),map=g,swap=bit,actions=len(p)*2,terms=np.count_nonzero(p),closure=closure,gap=gap,fees=fees,q=q[:3],actual=actual[:3],reward=actual.mean(),local=actual[:,j].mean()))
    return dict(steps=steps,reward=actual.mean(),actions=sum(t['actions'] for t in steps),terms=sum(t['terms'] for t in steps))
def run(seed):
    r=np.random.default_rng(seed);p=r.permutation(64);inv=np.argsort(p);order=r.permutation(64)
    actions=r.integers(2,size=8192);initial=r.integers(64);noise=r.random(len(actions))<.2;goals=r.random((256,64))
    out=dict(seed=seed,goals=goals[:3],actions=actions,exception=order[0])
    for w,n in [('single',1),('scattered',32)]:
        true=np.zeros((64,2,64));rev=np.isin(np.arange(64),order[:n])
        for u in range(64):
            for button in [0,1]:
                for e in [0,1]:true[p[u],button,p[(u*2)%64+((u%2)^button^e^int(rev[p[u]]))]]=[.8,.2][e]
        x=[initial]
        for button,e in zip(actions,noise):
            u=inv[x[-1]];x.append(p[(u*2)%64+((u%2)^button^int(e)^int(rev[x[-1]]))])
        c=np.zeros_like(true);np.add.at(c,(x[:-1],actions,x[1:]),1)
        world=dict(stream=x,free={},paid={})
        for k in ['physical','once','each','raw','oracle']:
            maps=learn(c,k)
            for label,fee in [('free',0.),('paid',.1)]:
                world[label][k]=plan(true if k=='oracle' else c,maps,true,goals,fee,order[0])
        for label in ['free','paid']:
            models=world[label]
            for model in models.values():
                model['regret']=models['oracle']['reward']-model['reward']
                model['local']=models['oracle']['steps'][0]['local']-model['steps'][0]['local']
        out[w]=world
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6700,6720)],default=lambda x:x.tolist(),allow_nan=False))
