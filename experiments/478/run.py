from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s477',here.parent/'477/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r478.views import Views,Flat
from pm7.integrated.r475.joint import Group
names=['Bridge','Local','Frozen','Mean','Noise','Exact','Flat','Average']
load=prev.load
def world(seed):
    rng=np.random.default_rng([seed,475])
    draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    D=draw();w=draw();dur=np.r_[52,rng.integers(36,69,20)]
    a=[rng.normal(size=8)]
    for n,m in zip(dur,[np.eye(8)]+[D]*8+[draw() for _ in range(4)]+[D]*8):
        w=w@m
        for _ in range(n):a.append(np.sqrt(.96)*a[-1]@w+.2*rng.normal(size=8))
    d=rng.integers(3,7,len(a));d[1+sum(dur[:9]):1+sum(dur[:13])]=rng.integers(7,12,sum(dur[9:13]));d[-1]=14
    levels=np.repeat(a,d,axis=0);s=levels+.2*rng.normal(size=levels.shape)
    rng=np.random.default_rng([seed,476]);target=levels+.2*rng.normal(size=s.shape)
    mask=np.ones_like(s,dtype=bool)
    for i in range(0,len(s),9):mask[i:i+9,rng.choice(8,2,replace=False)]=False
    hidden=levels
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,2048,2048*(seed-43200))
    code=2.*np.unpackbits(code[:,None],axis=1)-1
    cut=sum(d[:1+sum(dur[:13])])
    def join(x,c):return np.vstack([c[:1024],x[:cut],c[1024:],x[cut:]])
    rng=np.random.default_rng([seed,478])
    Q=np.linalg.qr(rng.normal(size=(16,16)))[0]
    latent=join(hidden,code)
    channels=np.column_stack([latent,rng.normal(size=latent.shape)])
    clean=channels@Q
    assert np.allclose(clean@Q.T,channels)
    x=clean+.2*rng.normal(size=clean.shape)
    u=rng.normal(size=x.shape)+.2*rng.normal(size=x.shape)
    y=join(s,code+.2*rng.normal(size=code.shape))
    t=join(target,code+.2*rng.normal(size=code.shape))
    cm=np.ones_like(code,bool)
    for i in range(0,len(cm),9):cm[i:i+9,rng.choice(8,2,replace=False)]=False
    m=join(mask,cm)
    return np.where(m,y,np.nan),x,u,x@Q.T[:,:8],t,d,dur,cut

def schedule(d,dur,cut):
    idx=np.repeat(np.arange(len(d)),d)
    I=np.arange(0,sum(d[:-1]),5);I=I[(idx[I]>=53)&((I+11<cut)|(I>=cut))]
    shift=1024+1024*(I>=cut)
    jm=I+shift
    future=np.column_stack([jm+2,jm+6,jm+11,np.cumsum(d)[idx[I]]+shift])
    code=np.r_[np.arange(1013),1024+cut+np.arange(1013)]
    return jm,future,idx[I],code

def predict(ch,y,x,u,exact,jm,code):
    paths=[Group(ch,k) for k in [names[:3],['Mean'],['Noise'],['Exact']]]
    views=Views();flat=Flat()
    scored=set(jm)|set(code);p={};states=[];baseline=[];flags=[]
    for i,(obs,aux,other,ref) in enumerate(zip(y,x,u,exact)):
        state,avg=views.step(obs,aux,other,ref)
        states.append(state);baseline.append(avg)
        direct=flat.step(state[0],obs)
        for path,val in zip(paths,state):path.step(val,None)
        flags.append([path.n==1 for path in paths])
        if i in scored:
            p[i]=np.concatenate([*[path.forecast() for path in paths],direct[:,None],np.tile(avg,(4,1,1))],axis=1)
    banks=[paths[k].models[0].m.maps() for k in [0,3]]
    return np.array(states),np.array(baseline),np.array(flags),p,banks

def run(r,v,z):
    ch=prev.prev.prev.prev.prefix(r,v,z);seed=z['seed']
    y,x,u,exact,t,d,dur,cut=world(seed)
    jm,future,ix,code=schedule(d,dur,cut)
    states,avg,flags,p,banks=predict(ch,y,x,u,exact,jm,code)
    I=np.arange(len(t))
    sets=[I[:1024],I[1024+cut:2048+cut],I[1024:1088],I[2048+cut:2112+cut],np.r_[I[1024:1024+cut],I[2048+cut:]]]
    def reconstruction(g):
        keep=np.isnan(y[g])
        return ((states[g]-t[g,None])**2).transpose(0,2,1)[keep].mean(0)
    rec=np.stack([reconstruction(g) for g in sets])
    loss=((np.stack([p[i] for i in jm])-t[future][:,:,None])**2).mean(3)
    cf=code[:,None]+[2,6,11,6]
    codeerr=((np.stack([p[i] for i in code])-t[cf][:,:,None])**2).mean(3)
    ce=np.stack([block[:,:3].mean(0) for block in np.split(codeerr,2)])
    starts=1+np.cumsum(dur[:-1]);j=np.searchsorted(starts,ix,side='right')-1;pos=ix-starts[j]+1
    early=(pos>=2)&(pos<=8);masks=[early&(j>=4)&(j<8),early&(j>=8)&(j<12),early&(j>=12)]
    m=np.stack([loss[k].mean(0) for k in [*masks,masks[0]|masks[2],pos==1]]+[loss.mean(0)])
    level=np.array([[prev.prev.prev.prev.prev.prev.probe(bank,np.array(q['u']),np.array(q['v']))[2].mean() for q in z['probes']] for bank in banks])
    old=np.array(z['level'])[:,2];pool=m[3,:3].mean(0)
    def tests(k,l):
        return [*(rec[:,[0,3][l]]<=.5*rec[:,1:3].min(1)),*[m[i,3,k]<=.85*m[i,3,1:3].min() for i in [0,2]],pool[k]<=.95*min(pool[1:3]),*(m[5,:3,k]<=1.05*m[5,:3,1]+.005),m[1,3,k]<=1.2*m[1,3,1]+.01,*(level[l]<=1.2*old+.01)]
    checks=[tests(0,0),tests(5,1)]
    examples=[]
    for iscode,ids,targets in [(True,code,cf),(False,jm,future)]:
        for k in sorted(set(range(0,len(ids),64))|{int(np.searchsorted(ids,cut+1024 if iscode else cut+2048))}):
            i=ids[k];examples.append(dict(code=iscode,i=i,x=x[i],u=u[i],mask=np.isfinite(y[i]),input=np.nan_to_num(y[i]),state=states[i],actual=t[i],pred=p[i],target=t[targets[k]]))
    return dict(seed=seed,means=m,code=ce,rec=rec,checks=checks,passed=list(map(all,checks)),flat=pool[0]<=.9*pool[6],banks=banks,level=level,old=old,examples=examples,flags=[np.flatnonzero(g) for g in flags.T])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(*t) for t in zip(*map(load,[463,465,470]))],default=lambda x:x.tolist(),allow_nan=False))
