from stream import *
from pm7.delayed_context_405 import Context,design
here=Path(__file__).resolve().parent

def features(i,P,M,h,g,sign):
    j=i-1
    contexts=[h[j],np.empty(0),None,h[j-512],g[j],sign[j:j+1]]
    return [design(P[j],M[i:i+32],v) for v in contexts]

def run(seed):
    rng,cmd,sign,d,dial,P,M,sensors=data(seed)
    a=cmd[:-32];far=a*sign[32:]+rng.normal(0,.05,len(a))
    tr=slice(8192,12256);h,_,p=relation(M,P)
    g=average((M[:,:,None]*P[:,None,:]).reshape(len(P),4))
    early=np.arange(12319,16352,32);test=np.arange(16415,24544,32)
    assert len(early)==127 and len(test)==255
    old=[];oldw=[];oldx=[]
    for z in [h,g,np.empty((len(h),0))]:
        X=np.column_stack([a,a[:,None]*z[:-32]/np.maximum(1e-6,np.sqrt((z[tr]**2).mean(0)))])
        w=fit(X[tr],far[tr]);oldw.append(w);oldx.append(X[test]);old.append(X@w)
    oldlog=np.column_stack([far]+old)
    def loss(x):return ((x[:,1:]-x[:,:1])**2).mean(0)
    past=loss(oldlog[early]);future=loss(oldlog[test])
    c=rng.normal(size=len(P));target=c*d+rng.normal(0,.05,len(P))
    practice=slice(12288,16384)
    w=fit(np.column_stack([c,c[:,None]*P])[practice],target[practice])
    training=[features(i,P,M,h,g,sign) for i in range(4096,16384,32)]
    models=[Context(np.vstack(v),P[4096:16384]) for v in zip(*training)]
    log=[];examples=[]
    for i in range(16384,len(P),32):
        sl=slice(i,i+32);X=features(i,P,M,h,g,sign)
        out=np.stack([m.predict(x) for m,x in zip(models,X)]+[P[sl]],1)
        pred=c[sl,None]*(w[0]+out@w[1:])
        log.append(np.column_stack([target[sl],pred,P[sl],out.reshape(32,-1)]))
        if i in [16384,17408,20480,24512]:
            for j in [0,31,int(np.argmax((pred[:,0]-target[sl])**2))]:
                q=i+j;k=(i-16384)//32;t=i+31
                examples.append(dict(t=q,sensors=sensors(q),motion=M[q],third=p[q],actual=P[q],last=P[i-1],signal=h[i-1],features=[x[j]/m.scale for x,m in zip(X,models)],maps=[m.map.w.copy() for m in models],codes=out[j],cmd=c[q],target=target[q],pred=pred[j],end=t,oldx=[x[k] for x in oldx],old=oldlog[t]))
        for m,x in zip(models,X):m.update(x,P[sl])
    log=np.vstack(log);device=loss(log[:,:8])
    msg=((log[:,10:].reshape(-1,7,2)-log[:,None,8:10])**2).mean((0,2))
    def gates(i):return [future[0 if i==0 else 1]<=.8*future[2],np.all(device[i]<=.9*device[1:4]),np.all(msg[i]<=.95*msg[1:4]),device[i]<=1.25*device[4]+.01]
    return dict(seed=seed,log=log,oldlog=oldlog[test],early=oldlog[early],past=past,future=future,device=device,msg=msg,examples=examples,w=w,oldw=oldw,gates=gates(0),passes=bool(all(gates(0))),product=bool(all(gates(4))),beats=bool(device[0]<=.9*device[4] and future[0]<=.9*future[1]),viable=bool(device[5]<=.9*device[2]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40500,40520)],default=lambda x:x.tolist(),allow_nan=False))
