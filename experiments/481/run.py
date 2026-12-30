from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s478',here.parent/'478/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r481.routing import fit,predict
from pm7.integrated.r478.views import Views
names=['Conditional','Raw','Residual','Random','Common','Direct','History']
def history(seed):
    y,x,u,ref,*_=prev.world(seed)
    v=Views()
    for inp in zip(y,x,u,ref):v.step(*inp)
    return v
def generate(seed):
    rng=np.random.default_rng([seed,481])
    kind=rng.permutation([0]*4+[1]*4);sign=rng.choice([-1,1],8)
    mix=np.linalg.qr(rng.normal(size=(8,8)))[0]
    Q=np.linalg.qr(np.random.default_rng([seed,478]).normal(size=(16,16)))[0]
    pairs=np.array([(a,b) for a in [-1.5,-.5,.5,1.5] for b in [-1.5,-.5,.5,1.5] if abs(a*b)<2])
    def draw(n,t):
        drivers=pairs[rng.integers(12,size=(n,t))]
        distraction=rng.normal(size=(n,t,5))
        aux=rng.normal(size=(n,t,8));xn=rng.normal(size=(n,t,16))
        yn=rng.normal(size=(n,t,8));tn=rng.normal(size=(n,t,8))
        mask=np.repeat(rng.random((n,(t+8)//9,8)).argsort(2).argsort(2)>=2,9,axis=1)[:,:t]
        return drivers,distraction,aux,xn,yn,tn,mask
    def sensor(d,z,a,xn,yn,tn,mask):
        echo=np.zeros(d.shape[:2])
        for lag,(k,w) in enumerate(zip(kind,sign),1):echo[:,lag:]+=.5*w*d[:,:-lag,k]
        hidden=np.concatenate([d,echo[:,:,None],z],2)@mix
        x=np.concatenate([hidden,a],2)@Q+.2*xn
        return np.where(mask,hidden+.2*yn,np.nan),x,hidden+.2*tn
    train=draw(1,4120)
    trial=draw(128,25)
    blocks=[np.repeat(a[:,None],8,1) for a in trial]
    for j in range(8):blocks[0][:,j,16]=[1.5*(-1)**(j%2),1.5*(-1)**((j//2)%2)]
    other=draw(128,25)
    for k in (1,2,3,4,6):blocks[k][:,4:,16]=other[k][:,None,16]
    return kind,sign,mix,sensor(*train),sensor(*[b.reshape(-1,*b.shape[2:]) for b in blocks])
def inputs(seed):
    kind,sign,mix,(y,x,_),(p,u,t)=generate(seed)
    v=history(seed);a=[]
    for q,b in zip(y[0],x[0]):
        a.append(np.where(np.isfinite(q),q,v.learn.predict(b)));v.learn.teach(b,q)
    a=np.stack(a);i=np.arange(16,4112)
    h=np.column_stack([np.ones(len(i)),a[i[:,None]+np.arange(-8,0)].reshape(len(i),64)])
    train=(h,a[i],a[i[:,None]+np.arange(1,9)])
    state=np.where(np.isfinite(p),p,u@v.learn.w.T)
    test=(np.column_stack([np.ones(len(t)),state[:,8:16].reshape(-1,64)]),state[:,16],t[:,17:25])
    return kind,sign,mix,train,test,v.learn.w

def score(kind,X,Y,P):
    base=np.flatnonzero(np.arange(len(Y))%8<4)
    swap=np.stack([base^k for k in (1,2,4)])
    changes=P[swap]-P[base]
    effects=Y[swap]-Y[base]
    losses=((P[base]-Y[base,None])**2).mean((0,3))
    scores=[]
    for k in range(2):
        g=kind==k
        norm=(effects[k][:,g]**2).mean()
        scores.append(np.stack([((changes[k][:,:,g]-effects[k][:,None,g])**2).mean((0,2,3))/norm,
                    (changes[1-k][:,:,g]**2).mean((0,2,3))/norm,(changes[2][:,:,g]**2).mean((0,2,3))/norm,losses[:,g].mean(1)]))
    sums=np.stack([((changes[k]-effects[k][:,None])**2).mean(3) for k in [0,1]])
    relevant=np.where(kind[None,None,:]==0,sums[0],sums[1]).mean((0,2))
    delta=(changes**2).mean(4)
    irrelevant=np.where(kind[None,None,:]==0,delta[1],delta[0]).mean((0,2))
    denom=np.where(kind[None,:,None]==0,effects[0],effects[1])
    ratios=np.stack([relevant,irrelevant,delta[2].mean((0,2))])/(denom**2).mean()
    dist=np.sqrt(((X[swap]-X[base])**2).sum(2)).mean(1)
    return np.stack(scores),ratios,losses.mean(1),dist

def run(seed):
    kind,sign,mix,train,(h,x,y),receptor=inputs(seed)
    model=fit(*train,seed);m,p=predict(model,h,x)
    by,rat,loss,dist=score(kind,x,y,p)
    grouping=np.array([np.array_equal(np.equal.outer(g,g),np.equal.outer(kind,kind)) for g in model['ids']])
    checks=np.stack([np.r_[grouping,True,True],rat[0]<=.2,rat[1]<=.10,rat[2]<=.15,loss<=.95*loss[6],loss<=1.05*loss[5]+.005])
    ids=np.arange(32)
    return dict(seed=seed,kind=kind,sign=sign,mix=mix,receptor=receptor,model=model,by=by,rat=rat,loss=loss,dist=dist,checks=checks,passed=checks.all(0),h=h[ids],x=x[ids],y=y[ids],messages=m[ids],pred=p[ids])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(seed) for seed in range(43200,43220)],default=lambda x:x.tolist(),allow_nan=False))
