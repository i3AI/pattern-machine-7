import numpy as np,json
from pathlib import Path
import fit
def unit(t,h,rule,effect):
    return dict(t=t,h=h,rule=rule,effect=effect)
def tables(model,q):
    t,h,rule,e=[model[k] for k in ['t','h','rule','effect']]
    x=t[q];v=h[q]
    return rule[x@[4,2,1]],e[v[:,0],v[:,2]]
def branches(m,joint):
    t=m['t'];h=m['h']
    ids=t*2+h if joint else np.arange(16)
    labels,represent=np.unique(ids,return_index=True)
    q=np.indices((len(labels),)*3).reshape(3,-1).T
    rows=represent[q];base,e=tables(m,rows)
    colors=np.array([(.15+.7*(t==j))/(t==j).sum() if (t==j).any() and (t!=j).any() else np.full(16,1/16) for j in [0,1]])
    prob=np.array([[p[ids==v].sum() for v in labels] for p in colors])
    states=np.indices((2,2,2)).reshape(3,-1).T
    mass=prob[states[:,None,:],q[None,:,:]].prod(2)
    assert np.allclose(mass.sum(1),1)
    values=.15+.7*(np.stack([base,base^e],1)[None,:,:]==np.arange(2)[:,None,None])-[0,.15]
    return mass,values,rows
def encode(m,X):
    a,e=tables(m,X[:,:3]);b,_=tables(m,X[:,1:4]);c,_=tables(m,X[:,2:])
    return np.stack([a*4+b*2+c,(a^e)*4+b*2+c],1)
def run(seed):
    b=fit.run(seed);t=b['classes'];g=b['code'];h=b['models']['given']['code'];l=b['models']['simple']['code']
    z=np.indices((2,2,2)).reshape(3,-1).T
    true=unit(t,h,z[:,0]^(z[:,1]&z[:,2]),np.array([[0,1],[1,0]]))
    learned=unit(g,l,(b['distribution'][:,g==1].sum(1)>.5).astype(int)[b['upper']],b['effect'])
    r=np.random.default_rng(seed+7000);X=np.repeat(r.integers(16,size=(2048,5)),2,axis=0)
    goal=np.tile([0,1],2048);wanted=g[b['targets'][goal]]
    actual=encode(true,X);guess=encode(learned,X)
    mass,values,rows=branches(true,False);lm,lv,lr=branches(learned,True);rm,rv,rr=branches(learned,False)
    def expect(p,v):return (p@v.max(2).T).T
    def take(a,idx=guess,d=wanted):return a[d[:,None],idx]-[0,.15]
    blind=np.einsum('ij,kja->kia',lm,lv)
    estimates=dict(oracle=take(expect(mass,values),actual,goal),raw=take(expect(rm,rv)),joint=take(expect(lm,lv)),mode=take(lv.max(2)[:,lm.argmax(1)]),blind=take(blind.max(2)))
    estimates['wait']=estimates['joint']
    decisions={k:v.argmax(1) for k,v in estimates.items()};decisions['wait']=np.zeros(len(X),int)
    fixed=blind.argmax(2)[wanted,guess[np.arange(len(X)),decisions['blind']]]
    terminal=rv.argmax(2)
    outcome=np.stack([np.take_along_axis(values,terminal[j][None,:,None].repeat(2,0),2)[:,:,0]@mass.T for j in range(2)])
    blindtrue=np.einsum('ij,kja->kia',mass,values)
    sample=r.choice(len(X),32,replace=False)
    ix=np.flatnonzero(decisions['joint']!=decisions['mode'])
    if len(ix):sample[0]=ix[0]
    rowid=r.integers(4096,size=len(sample))
    models={}
    for k,v in estimates.items():
        a=decisions[k];idx=actual[np.arange(len(X)),a]
        payoff=outcome[wanted,goal,idx]-.15*a
        if k=='blind':payoff=blindtrue[goal,idx,fixed]-.15*a
        if k=='oracle':payoff=v.max(1)
        second=(values[goal[sample],rowid].argmax(1) if k=='oracle' else fixed[sample] if k=='blind' else terminal[wanted[sample],rowid])
        def metrics(s):
            return dict(error=abs(v[s]-estimates['oracle'][s]).mean(),correct=(a[s]==decisions['oracle'][s]).mean(),reward=payoff[s].mean(),regret=(estimates['oracle'][s].max(1)-payoff[s]).mean(),pulse=a[s].mean())
        models[k]=dict(all=metrics(slice(None)),effective=metrics(actual[:,0]!=actual[:,1]),values=v[sample],first=a[sample],second=second,payoff=payoff[sample])
    return dict(seed=seed,classes=t,source=h,learned=learned,targets=b['targets'],maxdiff=abs(estimates['raw']-estimates['joint']).max(),agree=(decisions['raw']==decisions['joint']).mean(),examples=X[sample],goal=goal[sample],intermediate=rows[rowid],models=models,branches=len(lr),states=guess[sample],weights=lm,representatives=lr,terminal=lv)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(3900,3920)],default=lambda a:a.tolist()))
