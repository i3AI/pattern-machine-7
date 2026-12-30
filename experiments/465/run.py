from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s464',here.parent/'464/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r464.transfer import fit,candidates,select
from pm7.integrated.r465.trust import Gain,features
names=['Learned','Current','Transfer','Half','Constant','Validation','Oracle','Frozen']
def world(seed):
    r=np.random.default_rng([seed,461]);r.normal(size=8)
    shift=.94*np.roll(np.eye(8),1,axis=1)*r.choice([-1.,1.],8)
    rng=np.random.default_rng([seed,465]);n=640
    labels=np.r_[rng.integers(3,size=256),np.full(128,2),rng.integers(2,size=128),rng.integers(2,size=128)+3]
    h=np.linalg.qr(rng.normal(size=(n,8,8)))[0]
    w=np.where((labels%2==0)[:,None,None],shift,-shift)
    other=.94*np.linalg.qr(rng.normal(size=h.shape))[0]
    w[labels==2]=other[labels==2];w[512:]=.5*(w[512:]+other[512:])
    x=rng.normal(size=(n,51,8))*prev.scale
    y=x@h;y[:,32:]=y[:,32:]@w
    return labels,x,y+.2*rng.normal(size=x.shape)

def forecast(x,y,bank):
    u,v=x[:,32:34],y[:,32:34];q=x[:,34:]
    h=fit(x[:,:32],y[:,:32],.032,0)
    opts=candidates(h,bank)
    prior,idx,_=select(u,v,opts)
    first,_,_=select(u[:,:1],v[:,:1],opts)
    ok=((u[:,1:]@first-v[:,1:])**2).sum((1,2))<(v[:,1:]**2).sum((1,2))
    validate=q@fit(u,v,2,first*ok[:,None,None])
    base=q@fit(u,v,2,0);delta=q@fit(u,v,2,prior)-base
    f=features(u@prior,v)
    rule=Gain(4);simple=Gain(1);weights=[];betas=[]
    for i,z in enumerate(f):
        if i==256:frozen=rule.r.w[:,0].copy()
        g=rule.predict(z)
        weights.append([g,simple.predict(z[:1]),float(np.clip(z@frozen,0,1)) if i>=256 else g])
        betas.append(rule.r.w[:,0].copy())
        for learner,feat in [(rule,z),(simple,z[:1])]:learner.observe(feat,delta[i,0],y[i,34]-base[i,0])
    return base,delta,validate,f,np.array(weights),np.array(betas),idx,ok

def windows(labels):
    i=np.arange(len(labels));late=(128<=i)&(i<256)
    return [late&(labels!=2),late&(labels==2),(i>=256)&(i<384),(i>=384)&(i<400),(i>=384)&(i<512),i>=512]
def score(loss,labels):
    means=np.stack([loss[w].mean(0) for w in windows(labels)])
    def tests(j):
        return [*[means[i,j]<=(.5 if i in [0,3,4] else 1.1)*means[i,1] for i in range(5)],
                means[5,j]<=.95*means[5,1],means[5,j]<=.95*means[5,2]]
    avg=means[[2,4,5]].mean(0)
    return dict(means=means,tests=tests(0),passes=all(tests(0)),simple=all(tests(5)),complexity=avg[0]<=.95*min(avg[4],avg[5]))
def run(v):
    seed=v['seed'];labels,x,y=world(seed)
    b,d,valid,f,g,beta,idx,ok=forecast(x,y,v['bank'])
    truth=y[:,35:];base=b[:,1:];change=d[:,1:]
    oracle=np.clip(((truth-base)*change).sum((1,2))/np.maximum((change**2).sum((1,2)),1e-12),0,1)
    p=np.stack([base+change*g[:,0,None,None],base,base+change,base+.5*change,base+change*g[:,1,None,None],valid[:,1:],base+change*oracle[:,None,None],base+change*g[:,2,None,None]],1)
    errors=((p-truth[:,None])**2).mean(3);loss=errors.mean(2)
    ex=[]
    for i in sorted(set([0,128,255,256,383,384,399,511,512,639,256+np.argmax(loss[256:384,0]-loss[256:384,1])])):
        ex.append(dict(i=i,x=x[i],y=y[i],pred=p[i],teach=b[i,0]+g[i,0]*d[i,0]))
    return dict(seed=seed,labels=labels,loss=loss,first=errors[:,:,0],features=f,weights=g,beta=beta,idx=idx,ok=ok,oracle=oracle,examples=ex,**score(loss,labels))
if __name__=='__main__':
    data=json.loads((here.parent/'464/results.json').read_text())
    (here/'results.json').write_text(json.dumps([run(v) for v in data],default=lambda x:x.tolist(),allow_nan=False))
