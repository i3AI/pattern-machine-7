from pathlib import Path
import numpy as np
import json
eye=np.eye(8)
def clips(rng,n=None):
    if n:
        p,d,a,b=rng.integers([8,2,2,2],size=(n,4)).T
        colors=rng.integers(2,8,(n,3))
    else:
        p,d,a,b,*c=np.indices((8,2,2,2,2,2,2)).reshape(7,-1)
        colors=np.stack(c,1)
    v=1-2*d
    w=v*(1-2*a)
    pos=np.stack([p-v,p,p+w],1)%8
    obs=np.stack([pos,(pos+colors)%8],2)
    frames=eye[obs].reshape(len(p),3,16)
    return frames[:,:2].reshape(-1,32),frames[:,1:].reshape(-1,32),a,b,(p+w+w*(1-2*b))%8

def init(rng,width,heads):
    return [rng.normal(size=(width,64))*(2/width)**.5,np.zeros(64),rng.normal(size=(64,8*heads))/8,np.zeros(heads*8)]
def forward(t,x):
    h=np.maximum(0,x@t[0]+t[1])
    z=(h@t[2]+t[3]).reshape(len(x),-1,8)
    e=np.exp(z-z.max(2,keepdims=True))
    return e/e.sum(2,keepdims=True),h
def fit(start,x,y,mask,checkpoints):
    t=[u.copy() for u in start]
    m,s=[[np.zeros_like(u) for u in t] for _ in range(2)]
    loss=0.
    for step,k in enumerate(range(32,len(x)+1,32),1):
        i=slice(k-32,k)
        q,h=forward(t,x[i])
        loss-=float((mask[i]*y[i]*np.log(q+1e-30)).sum())
        g=((q-y[i])*mask[i]/32).reshape(32,-1)
        dh=(g@t[2].T)*(h>0)
        for j,u in enumerate([x[i].T@dh,dh.sum(0),h.T@g,g.sum(0)]):
            m[j]=.9*m[j]+.1*u
            s[j]=.999*s[j]+.001*u*u
            t[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-8)
        if k in checkpoints:yield t,loss/k

def run(seed):
    rng=np.random.default_rng(seed)
    x,n,a,b,f=clips(rng,12288)
    xt,nt,at,bt,ft=clips(rng)
    x,n,a,b,f=[np.concatenate([u,v]) for u,v in zip((x,n,a,b,f),(xt,nt,at,bt,ft))]
    src=slice(8192)
    source,loss=next(fit(init(rng,32,2),x[src],n[src,16:24,None].transpose(0,2,1),np.eye(2)[a[src],:,None],[8192]))
    z=forward(source,x)[0]
    target=forward(source,n)[0]
    test=slice(12288,None)
    rows=np.arange(len(ft))
    j=2*a+b
    actual=nt[:,16:24].argmax(1)
    source_q=z[test][rows,at]
    tv=lambda m:np.abs(m).sum(-1).mean()/2
    out=dict(seed=seed,first=(source_q.argmax(1)==actual).mean(),loss=loss,
             color=tv(z[test]-np.repeat(z[test][::8],8,axis=0)),models={})
    demo=np.array([0,9,18,27,32,63,137,255])
    def read(h):return h[test][demo].reshape(len(demo),4,8).argmax(2).tolist()
    extra=clips(rng,len(x))[0]
    out.update(history=read(x),extra=read(extra),actions=np.stack([at,bt],1)[demo].tolist(),
               next=actual[demo].tolist(),final=ft[demo].tolist(),state=z[test][demo].round(5).tolist(),
               target=target[test][demo].round(5).tolist())
    start=init(rng,48,4)
    pos=x[:,16:24]
    code=z.reshape(-1,16)
    for name,c,h in [('forecast',code,None),('history',code,x),('noise',code,extra),('position',pos,None),('rescue',pos,x),('raw',None,x),('direct',None,x),('all',None,x)]:
        u=np.zeros((len(x),48))
        if c is not None:u[:,:c.shape[1]]=c
        if h is not None:u[:,16:]=h
        direct=name in ('direct','all')
        y=eye[f,None,:] if direct else np.tile(target,(1,2,1))
        mask=np.eye(4)[j] if direct else np.repeat(np.eye(2)[a],2,axis=1)/2
        offset=8192 if name=='all' else 0
        i=slice(8192-offset,12288)
        results=[]
        for t,L in fit(start,u[i],y[i],mask[i,:,None],[offset+512,offset+4096]):
            pred=forward(t,u[test])[0].reshape(-1,2,2,8)[rows,at]
            hit=pred[rows,bt].argmax(1)==ft
            assert np.allclose(pred.sum(-1),1)
            results.append(dict(acc=hit.mean(),tv=tv(pred-target[test]),loss=L,example=pred[demo].round(5).tolist()))
        out['models'][name]=results
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(700,720)]))
