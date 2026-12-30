from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s478',here.parent/'478/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r479.message import update,fit,encode
from pm7.integrated.r478.views import Views
load=prev.load
names=['Predictive','Variance','Wide','Frozen','StaticPCA','StaticWide','Random','Mean','Last','Old','Full','Constant','Original']
def data(ch,seed):
    y,x,u,exact,t,d,dur,cut=prev.world(seed)
    views=Views();g=prev.Group(ch,['Live']);s=[];old=[]
    for obs,a,b,e in zip(y,x,u,exact):
        v=views.step(obs,a,b,e)[0][0];s.append(v)
        g.step(v,None);old.append(g.forecast()[:2,0])
    return np.array(s),np.array(old),g.models[0].m.maps(),t,cut

def answers(s,ids):
    return np.stack([s[ids+3],(s[ids+5]+s[ids+6]+s[ids+7])/3],1)

def run(r,v,z,ref):
    seed=z['seed'];ch=prev.prev.prev.prev.prev.prefix(r,v,z)
    s,old,bank,t,cut=data(ch,seed)
    assert np.allclose(bank,ref['banks'][0])
    for e in ref['examples']:
        assert np.allclose(old[e['i']],np.array(e['pred'])[:2,0])
    split=1024+cut
    train=np.r_[np.linspace(128,1016,256,dtype=int),np.linspace(1152,split-8,256,dtype=int)]
    test=np.r_[np.arange(split,split+1017),np.arange(split+1024,len(s)-7)]
    hist=lambda ids:s[ids[:,None]+np.arange(-7,1)].reshape(-1,64)
    for n in range(256,split+1,64):f=update(s[max(0,n-1035):n])
    rand=np.linalg.qr(np.random.default_rng([seed,479]).normal(size=(64,8)))[0]
    def features(ids):
        h=hist(ids);base=encode(h,f)
        return [*base,*base,h@rand,h.reshape(-1,8,8).mean(1),s[ids],old[ids,0],h,np.zeros((len(ids),1))]
    Y=answers(s,train).reshape(-1,16)
    fits=[fit(x,Y) for x in features(train)]
    vals=features(test);vals[:3]=[v.copy() for v in vals[:3]]
    for n in range((split//64+1)*64,len(s)+1,64):
        use=(test>=n-1)&(test<n+63)
        if use.any():
            new=update(s[max(0,n-1035):n])
            for a,b in zip(vals[:3],encode(hist(test[use]),new)):a[use]=b
    pred=np.stack([((x-mx)@w+my).reshape(-1,2,8) for x,(mx,w,my) in zip(vals,fits)]+[old[test]],axis=2)
    target=answers(t,test)
    loss=((pred-target[:,:,None])**2).mean(3)
    parts=np.split(loss,[1017]);m=np.stack([p.mean(0) for p in parts]);early=np.stack([p[:64].mean(0) for p in parts])
    a=m.mean(1)
    def gates(k,var):
        best=a[:,[var,6,7,8]].min(1)
        return [*(a[:,k]<=.95*a[:,11]),*(a[:,k]<=1.05*a[:,10]+.005),any(a[:,k]<=.95*best),*(a[:,k]<=1.05*best+.005)]
    checks=[gates(0,1),gates(3,4),gates(9,1)]
    sample=np.r_[np.arange(0,1017,128),np.arange(1017,len(test),128)]
    return dict(seed=seed,means=m,early=early,checks=checks,passed=list(map(all,checks)),full=all(a[:,10]<=.95*a[:,11]),wide=all(a[:,2]<=.95*a[:,11]),I=test[sample],hist=hist(test[sample]).reshape(-1,8,8),inputs=[x[sample] for x in vals],pred=pred[sample],target=target[sample],calibration=train,split=split)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(*t) for t in zip(*map(load,[463,465,470,478]))],default=lambda x:x.tolist(),allow_nan=False))
