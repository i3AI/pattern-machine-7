from pathlib import Path
import json,sys,importlib.util,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s465',here.parent/'465/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
base=prev.prev.prev
from pm7.integrated.r466.shared import Store,fit
from pm7.integrated.r464.transfer import fit as correct
from pm7.integrated.r465.trust import Gain,features
names=['Joint','Separate','Local','Pooled','Exact']
def load(n):return json.loads((here.parent/str(n)/'results.json').read_text())

def prefix(r,v):
    seed=r['seed'];assert seed==v['seed']
    ch=base.Forward(seed);t=0
    for j,visit in enumerate(base.stream(seed,np.array(r['initial']))):
        for k,(_,y) in enumerate(visit):
            p,info=ch.predict_all()
            assert info['choice']==r['choices'][t][2] and np.allclose(((p-y[32::2].mean(0))**2).mean(1),r['log'][j][k][:8])
            ch.learn(y[:32].mean(0));t+=1
    labels,x,y=prev.world(seed)
    a,d,_,f,g,_,_,_=prev.forecast(x,y,ch.stored())
    assert np.allclose(g,v['weights']) and np.allclose(((a[:,1:]+d[:,1:]*g[:,0,None,None]-y[:,35:])**2).mean((1,2)),np.array(v['loss'])[:,0])
    gain=Gain(4)
    for i,z in enumerate(f):gain.observe(z,d[i,0],y[i,34]-a[i,0])
    return ch,gain

def world(seed):
    r=np.random.default_rng([seed,461]);r.normal(size=8)
    A=.94*np.roll(np.eye(8),1,axis=1)*r.choice([-1.,1.],8)
    rng=np.random.default_rng([seed,466]);C=.94*np.linalg.qr(rng.normal(size=(8,8)))[0]
    ortho=lambda n:np.linalg.qr(rng.normal(size=(n,8,8)))[0]
    h=ortho(256);w=np.stack([A]*32+[C]*96+list(.94*ortho(64))+[A]*32+[-A]*32)
    x=rng.normal(size=(256,51,8))*prev.prev.scale
    y=x@h;y[:,32:]=y[:,32:]@w;y+=.2*rng.normal(size=y.shape)
    levels=[]
    for law in [C,A,-A]:
        z=rng.normal(size=8)
        for _ in range(48):
            z=z@law+np.sqrt(1-.94**2)*rng.normal(size=8)
            levels.append(z+rng.normal(size=(64,8)))
    return x,y,w,np.stack(levels),np.repeat([C,A,-A],48,axis=0)

def score(dev,levels,old):
    dv=np.stack([dev[i:i+n].mean(0) for i,n in [(0,32),(96,32),(128,64),(192,32),(224,32)]])
    lv=levels.reshape(3,48,5);early=lv[:,3:8].mean(1);late=lv[:,-16:].mean(1)
    good=lambda x:x[0]<=1.15*x[1]+.01 and x[0]<=.5*x[2]
    devices=[good(dv[0]),dv[1,0]<=.5*min(dv[1,1:3]),dv[2,0]<=1.1*dv[2,2],good(dv[3]),good(dv[4])]
    back=[early[0,0]<=.5*min(early[0,1:4]),sum(old[3:8])>=3]
    keep=[good(x) for x in early[1:]]+[x[0]<=1.15*x[1]+.01 for x in late[1:]]
    return dict(devices=devices,back=back,keep=keep,acquired=devices[1] and all(back),retained=all(keep+devices[3:]),passes=all(devices+back+keep))

def run(r,v):
    from copy import deepcopy
    seed=r['seed'];ch,g=prefix(r,v)
    a,b=Store(ch),Store(ch)
    gains=[g,deepcopy(g),deepcopy(g)]
    x,y,w,L,T=world(seed);dev=[];levels=[];events=[];ex=[];old=[];oracles=[];choices=[]
    h=correct(x[:,:32],y[:,:32],.032,0)
    prevmean=ch.hist[-1]
    for i,(X,Y,H,W) in enumerate(zip(x,y,h,w)):
        u=X[32:34];z=Y[32:34];q=X[34:]
        local=q@correct(u,z,2,0);exact=q@correct(u,z,2,H@W)
        p=[];idx=[];weights=[]
        for gain,maps in zip(gains,[a.stored(),b.stored(),[fit(a.life)]]):
            options=H@np.stack([a.zero,*maps])
            k=((u@options-z)**2).sum((1,2)).argmin()
            f=features((u@options[k])[None],z[None])[0]
            d=q@correct(u,z,2,options[k])-local
            weight=gain.predict(f);p.append(local+weight*d);idx.append(k);weights.append(weight)
            gain.observe(f,d[0],Y[34]-local[0])
        pred=np.stack([p[0],p[1],local,p[2],exact])
        dev.append(((pred[:,1:]-Y[35:])**2).mean((1,2)))
        choices.append([idx,weights])
        if i in [0,31,32,64,127,128,191,192,223,224,255]:
            ex.append(dict(i=i,x=X,y=Y,pred=pred,h=H,options=a.stored()))
        event=a.add(X[34]@H,Y[34])
        if event is not None:events.append([i,*event])
    saved=a.stored()
    # Level ranking begins without device scores. Stored fits and pending updates persist.
    a.errors.clear();b.errors.clear()
    for i,Y in enumerate(L):
        pa,j=a.rank(prevmean);pb,k=b.rank(prevmean)
        pred=np.stack([pa[j],pb[k],pa[-1],prevmean@fit(a.life),prevmean@T[i]])
        target=Y[32::2].mean(0)
        old.append(bool(j>0 and j<len(pa)-1 and any(a.stored()[j-1] is z for z in saved)))
        oracles.append(((pa[:-1]-target)**2).mean(1).min())
        levels.append(((pred-target)**2).mean(1))
        if i%48 in [0,2,3,7,47]:
            ex.append(dict(i=i+256,x=prevmean,target=target,pred=pred,all=pa,idx=j))
        z=Y[:32].mean(0)
        event=a.add(prevmean,z);b.add(prevmean,z)
        if event is not None:events.append([i+256,*event])
        prevmean=z
    dev=np.stack(dev);levels=np.stack(levels)
    return dict(seed=seed,dev=dev,levels=levels,old=old,oracle=oracles,events=events,examples=ex,choices=choices,saved=saved,**score(dev,levels,old))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(r,v) for r,v in zip(load(463),load(465))],default=lambda x:x.tolist(),allow_nan=False))
