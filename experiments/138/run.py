import numpy as np,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'137'))
import fit
def table(m,x):
    t,h=m['t'][x],m['h'][x]
    return m['rule'][t@[4,2,1]],m['effect'][h[:,0],h[:,2]]
def encode(m,x):
    a,e=table(m,x[:,:3]);b,_=table(m,x[:,1:4]);c,_=table(m,x[:,2:])
    return np.stack([a*4+b*2+c,(a^e)*4+b*2+c],1)
states=np.indices((2,2,2)).reshape(3,-1).T
H=np.indices((2,2)).reshape(2,-1).T
def get(m,e,p):
    mass=np.where(states[:,None,:]==states,1-e,e).prod(2)
    bits=m['rule'][:,None]^np.arange(2)
    goals=np.arange(2)[:,None,None,None]
    pulse=np.stack([np.repeat(m['rule'][:,None],2,1),bits],axis=2)
    terminal=np.where(goals==pulse[None],1-e,e)-[0,.15]
    u=p[states[:,0]];v=p[states[:,2]]
    probs=np.stack([(1-u)*(1-v),(1-u)*v,u*(1-v),u*v],1)
    active=probs@m['effect'].reshape(4)
    mix=np.column_stack([1-active,active])
    val=(terminal.max(3)*mix).sum(2)@mass.T
    mask=(terminal*mix[:,:,None]).sum(2)
    return dict(val=val,terminal=terminal,mass=mass,active=active,mask=mask,mix=mix)
def joint(m,e,p):
    rows=np.indices((4,4,4)).reshape(3,-1).T;t=rows//2;h=rows%2
    weights=(np.where(t[None]==states[:,None,:],1-e,e)*np.where(h,p[t],1-p[t])).prod(2)
    a=m['rule'][t@[4,2,1]];b=m['effect'][h[:,0],h[:,2]]
    val=np.where(np.arange(2)[:,None,None]==np.stack([a,a^b],1)[None],1-e,e)-[0,.15]
    return val.max(2)@weights.T
def run(seed):
    b=fit.run(seed);t=b['classes'];h=b['models']['given']['code'];g=b['code'];l=b['models']['simple']['code']
    true=dict(t=t,h=h,rule=states[:,0]^(states[:,1]&states[:,2]),effect=np.array([[0,1],[1,0]]))
    learned=dict(t=g,h=l,rule=(b['distribution'][:,g==1].sum(1)>.5).astype(int)[b['upper']],effect=b['effect'])
    r=np.random.default_rng(seed+9000);e=r.uniform(.1,.25);p=np.array([.1,.9])
    x=r.integers(16,size=(1024,3));act=r.integers(2,size=1024)
    a,d=table(true,x);y=a^(act&d)^(r.random(1024)<e);z=(r.random(1024)<p[y]).astype(int)
    alias=np.array([np.flatnonzero((t==i)&(h==j)) for i in range(2) for j in range(2)])
    nxt=alias[2*y+z,r.integers(4,size=len(y))]
    c,f=table(learned,x);expected=c^(act&f)
    err=((expected!=g[nxt]).sum()+.5)/1025
    w=np.array([(l[nxt][g[nxt]==i].sum()+.5)/((g[nxt]==i).sum()+1) for i in range(2)])
    assert np.array_equal(t,g) and np.array_equal(l^l[0],h^h[0]) and np.array_equal(true['rule'],learned['rule']) and np.array_equal(true['effect'],learned['effect'])
    X=np.repeat(r.integers(16,size=(2048,5)),2,axis=0);goal=np.tile([0,1],2048)
    code=encode(learned,X);assert np.array_equal(code,encode(true,X))
    actual=get(true,e,p);fitted=get(learned,err,w);prior=get(learned,.15,np.full(2,.5))
    ind=get(learned,err,np.full(2,(l[nxt].sum()+.5)/1025))
    J=joint(learned,err,w)
    assert np.allclose(actual['val'],joint(true,e,p))
    plans=dict(joint=J,conditional=fitted['val'],independent=ind['val'],old=prior['val'],masked=fitted['val'],oracle=actual['val'])
    def query(T):return T[goal[:,None],code]-[0,.15]
    optimum=query(plans['oracle']);models={}
    sample=r.choice(len(X),32,replace=False)
    bad=np.flatnonzero(query(J).argmax(1)!=query(ind['val']).argmax(1))
    if len(bad):sample[0]=bad[0]
    middle=r.integers(16,size=(len(sample),3));idx=t[middle]@[4,2,1];response=h[middle[:,0]]^h[middle[:,2]]
    for k,A in plans.items():
        pred=query(A);first=pred.argmax(1)
        eq=actual if k=='oracle' else prior if k=='old' else ind if k=='independent' else fitted
        terminal=eq['terminal'].argmax(3)
        if k=='masked':terminal=eq['mask'].argmax(2)[:,:,None].repeat(2,2)
        score=(np.take_along_axis(actual['terminal'],terminal[...,None],3)[...,0]*actual['mix']).sum(2)@actual['mass'].T
        pay=query(score)[np.arange(len(X)),first]
        models[k]=dict(error=abs(pred-optimum).mean(),agree=(first==optimum.argmax(1)).mean(),regret=(optimum.max(1)-pay).mean(),reward=pay.mean(),values=pred[sample],first=first[sample],second=terminal[goal[sample],idx,response],payoff=pay[sample])
    return dict(seed=seed,learned=learned,true=true,noise=e,estimate=err,rate=w,training=x[:12],actions=act[:12],observed=nxt[:12],examples=X[sample],goal=goal[sample],intermediate=middle,models=models,code=code[sample],active=fitted['active'],actual=actual['active'],mass=fitted['mass'],maxdiff=abs(J-fitted['val']).max(),equal=np.array_equal(query(J).argmax(1),query(fitted['val']).argmax(1)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(4000,4020)],default=lambda a:a.tolist()))
