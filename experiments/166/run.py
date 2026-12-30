from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'165/run.py'))
prob,pool,compress=[a[k] for k in ['prob','pool','compress']]
def learn(c,fee):
    group=np.arange(64);bit=np.zeros(64,int);out=[]
    for h in range(6):
        n=len(c);flip=(c[:,0].argmax(1)>c[:,1].argmax(1)).astype(int)
        c=c[np.arange(n)[:,None],np.arange(2)[None,:]^flip[:,None]]
        bit=bit^flip[group];f=fee[np.arange(64)[:,None],np.arange(2)[None,:]^bit[:,None]]
        types=np.unique(f[np.unique(group,return_index=True)[1]],axis=0,return_inverse=True)[1]
        g=np.zeros(n,int);offset=0
        for i in np.unique(types):
            z=types==i
            g[z]=a['cluster'](prob(c)[z].reshape(z.sum(),-1))+offset;offset=int(g[z].max()+1)
        before=group;group=g[group];out.append((before,group,bit));c=compress(pool(c,g),g)
    return out
def plan(c,maps,true,goals,fee,j,late):
    v=actual=goals;steps=[]
    for before,g,bit in maps:
        buttons=np.arange(2)[None,:]^bit[:,None]
        aligned=c[np.arange(64)[:,None],buttons];local=fee[np.arange(64)[:,None],buttons]
        p=prob(pool(compress(aligned,before),g))
        weight=aligned.sum(2);fees=pool((weight*local)[:,:,None],g)[:,:,0]/np.maximum(1,pool(weight[:,:,None],g)[:,:,0])
        q=(v@p.reshape(-1,v.shape[1]).T).reshape(len(v),-1,2)-fees
        v=q.max(2);now=q[:,g]+(fees[g]-local if late else 0)
        act=now.argmax(2)^bit
        real=(actual@true.reshape(-1,64).T).reshape(len(v),64,2)-fee
        actual=np.take_along_axis(real,act[:,:,None],axis=2)[:,:,0]
        full=compress(true[np.arange(64)[:,None],buttons],before)
        closure=max(np.abs(full[g==i,None]-full[g==i][None]).sum(3).max()/2 for i in range(len(p)))
        gap=max(np.ptp(local[g==i],axis=0).max() for i in range(len(p)))
        steps.append(dict(groups=len(p),map=g,swap=bit,terms=np.count_nonzero(p),closure=closure,gap=gap,q=q[0],press=act[0],actual=actual[0],reward=actual.mean(),local=actual[:,j].mean()))
    return dict(steps=steps,reward=actual.mean(),actions=sum(t['groups']*2 for t in steps),terms=sum(t['terms'] for t in steps))
def run(seed):
    r=np.random.default_rng(seed);p=r.permutation(64);inv=np.argsort(p);order=r.permutation(64)
    actions=r.integers(2,size=8192);initial=r.integers(64);noise=r.random(len(actions))<.2;goals=r.random((256,64))
    out=dict(seed=seed,goals=goals[0],actions=actions,exception=order[0])
    for w,n in [('scattered',32)]:
        true=np.zeros((64,2,64));rev=np.isin(np.arange(64),order[:n])
        for u in range(64):
            for button in [0,1]:
                for e in [0,1]:true[p[u],button,p[(u*2)%64+((u%2)^button^e^int(rev[p[u]]))]]=[.8,.2][e]
        x=[initial]
        for button,e in zip(actions,noise):
            u=inv[x[-1]];x.append(p[(u*2)%64+((u%2)^button^int(e)^int(rev[x[-1]]))])
        c=np.zeros_like(true);np.add.at(c,(x[:-1],actions,x[1:]),1)
        j=r.integers(64);out.update(stream=x,rare_name=j,missing=int((c.sum(2)==0).sum()))
        phys=np.tile([0.,.1],(64,1));rare=np.zeros_like(phys);rare[j,1]=.1
        maps={k:a['learn'](c,v) for k,v in dict(raw='raw',physical='physical',average='each').items()}
        maps['late']=maps['average'];maps['oracle']=maps['raw']
        for label,fee in dict(button=phys,rare=rare,effect=np.where(rev[:,None],phys[:,::-1],phys)).items():
            observed=fee*(c.sum(2)>0);maps['joint']=learn(c,observed)
            models={k:plan(true if k=='oracle' else c,g,true,goals,fee if k=='oracle' else observed,j,k=='late') for k,g in maps.items()}
            assert not out['missing']
            for model in models.values():
                model['regret']=models['oracle']['reward']-model['reward']
                model['local']=models['oracle']['steps'][0]['local']-model['steps'][0]['local']
            out[label]=dict(fee=fee,models=models)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6800,6820)],default=lambda x:x.tolist(),allow_nan=False))
