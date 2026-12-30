import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r786.unit import Tree,Flat,P,pairs,observe
names=['Repeat','Uniform','Local','Exchange','History','Zero','Flat']
def world(k):
    r=np.random.default_rng([786,k]);i=r.integers(6,size=4);j=r.integers(6)
    def seq(n):
        x=r.choice([-1,1],(n,2,4,4))
        a=r.choice([-1,1],(n,4))
        g,h=P[j];a[:,h]=a[:,g]*np.cumprod(np.where(r.random(n)<.08,-1,1))*r.choice([-1,1])
        y=np.roll(a,1,0)*np.where(r.random(a.shape)<.06,-1,1)
        for b,(l,m) in enumerate(P[i]):
            x[:,:,b,m]=x[:,:,b,l]*np.stack([a[:,b],y[:,b]],1)
        return x
    return i,j,seq(32768),seq(4100)
def run(k):
    i,j,x,z=world(k);r=np.random.default_rng([786,k,1])
    q=j*36+6*i[P[j,0]]+i[P[j,1]]
    models=[Tree('Repeat'),Tree('Uniform'),Tree('Local'),Tree('History'),Flat()]
    n=4096;idx=np.arange(n);b=r.integers(4,size=n)
    target=[np.stack([4*b+P[i[b],0],4*b+P[i[b],1]],1),np.tile((4*P[j,:,None]+P[i[P[j]]]).ravel(),(n,1))]
    for A in target:
        A[:]=np.take_along_axis(A,r.random(A.shape).argsort(1),1)
    test=r.random((n,2,4));data=[];cost=[];logs=[];state=[]
    for t in range(0,len(x),128):
        u=r.random((128,2,4))
        for m,model in enumerate(models[:3]):
            raw=observe(x[t:t+128],model.choice(),m==1 or t%512==0,u)
            a,c=pairs(raw).transpose(1,0,2,3)
            model.train(a,c)
            if m==0:
                models[3].train(c,c);models[4].train(a,c)
        if t+128 not in (512,8192,32768):continue
        views=[observe(z[:n],model.choice(),m==1,test) for m,model in enumerate(models[:3])]
        views+=[views[0],views[0]]
        preds=[model.predict(pairs(v[:,int(m==3)])) for m,(model,v) in enumerate(zip(models,views))]
        state.append([np.r_[l,h] for l,h,_,_ in preds])
        for level,h in enumerate([1,4]):
            A=target[level];y=z[h:h+n,1].reshape(n,16)[idx[:,None],A]
            out=[]
            for l,g,v,w in preds:
                out.append(v[idx,b]*(l[b]==i[b]) if not level else w*(g==q))
            l,g,v,w=preds[0];ix=(idx+n//2)%n
            ex=v[ix,b]*(l[b]==i[b]) if not level else w[ix]*(g==q)
            pred=np.column_stack([*out[:3],ex,out[3],np.zeros(n),out[4]])*y[:,1:].prod(1)[:,None]
            loss=(pred-y[:,:1])**2;cost.append(loss.mean(0))
            logs.append(np.column_stack([pred,y[:,0],A[:,0]]))
            def sample(s):
                inputs=[views[m][s,0].ravel() for m in range(3)]+[views[0][ix[s],0].ravel(),views[0][s,1].ravel(),np.zeros(16),views[0][s,0].ravel()]
                return dict(t=s,x=np.stack(inputs),a=A[s],given=y[s,1:],true=y[s,0],pred=pred[s])
            data.append([sample(0),sample(loss[:,0].argmax())])
    np.save(here/f'raw{k}.npy',logs);np.save(here/f'state{k}.npy',state)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([786,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
