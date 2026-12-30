from pathlib import Path
import sys,json,numpy as np
from itertools import permutations
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.stack_v1 import Stack,Span
def windows(x,k):
    return np.lib.stride_tricks.sliding_window_view(x,k,axis=0).swapaxes(1,2)
def run(seed):
    g=np.random.default_rng(seed)
    phrases=g.permutation(list(permutations(range(4))))[:8]
    notes=np.linalg.qr(g.normal(size=(4,4)))[0]
    def recording(d,n):
        i=(g.integers(8)+np.arange(8*n))%8
        ids=np.column_stack([i,(i+d)%8]).ravel()
        labels=phrases[ids].ravel()
        return notes[labels]+g.normal(0,.1,(len(labels),4)),labels,set(zip(ids[:-1],ids[1:]))
    def pairs(x):
        f=windows(x,4)
        return np.concatenate([f[:-8],f[8:]],1),np.concatenate([windows(x,8)[:-8],f[12:]],1)
    stack=Stack()
    raw=Span(key=np.arange(4),capacity=160,width=8,d=4)
    wide=Span(capacity=112,width=12,d=4)
    C=np.eye(33)
    B=np.zeros((33,16))
    seen=set()
    for d in g.permutation([0,2,4]*4):
        x,_,edges=recording(d,32)
        seen|=edges
        stack.learn(windows(x,4))
        short,long=pairs(x)
        for a in short:raw.observe(a)
        for a in long:wide.observe(a)
        z=np.c_[long[:,:8].reshape(-1,32),np.ones(len(long))]
        C+=z.T@z
        B+=z.T@long[:,8:].reshape(-1,16)
    assert len(seen)==48
    allx=[];labels=[];offsets=[]
    for d in [3,6]*2:
        x,label,edges=recording(d,16)
        assert not (seen&edges)
        _,a=pairs(x)
        assert np.array_equal(a[11,:8],x[11:19]) and np.array_equal(a[11,8:],x[23:27])
        allx.extend(a)
        labels.extend(np.lib.stride_tricks.sliding_window_view(label,4)[12:])
        offsets.extend(np.arange(len(a))%4)
    x=np.stack(allx)
    offsets=np.array(offsets)
    target=x[:,8:]
    short=x[:,4:8]
    pred,j,probs=stack.read(short)
    direct,_=Span.read(raw.means[:raw.size],np.arange(4),short)
    long,_=Span.read(wide.means[:wide.size],np.arange(8),x[:,:8])
    ridge=(np.c_[x[:,:8].reshape(-1,32),np.ones(len(x))]@np.linalg.solve(C,B)).reshape(-1,4,4)
    pred=np.concatenate([pred,direct[:,None,4:],long[:,None,8:],ridge[:,None]],1)
    assert np.allclose(probs.sum(2),1)
    for i in [0,1,100,2000]:
        assert j[i]==np.argmin(((stack.low.means[:stack.low.size]-short[i])**2).sum((1,2)))
        for k in (0,1):
            centers=stack.high.means[:stack.high.size]
            w=np.exp(-((centers[:,0]-np.eye(32)[(j[i]+k)%32])**2).sum(1)/.25)
            assert np.allclose(np.average(centers[:,1],axis=0,weights=w),probs[i,k])
    loss=((pred-target[:,None])**2).sum(-1).mean(-1)
    choices=(pred@notes.T).argmax(-1)
    hits=(choices==np.array(labels)[:,None]).mean(2)
    def stats(ix):return [loss[ix].mean(0),hits[ix].mean(0)]
    total=stats(slice(None))
    aligned=stats(offsets==0)
    partial=stats(offsets!=0)
    l,a=total
    def example(i):
        return dict(i=i,offset=offsets[i],x=x[i,:8],target=target[i],notes=labels[i],pred=pred[i],loss=loss[i],choices=choices[i],slot=j[i],probs=probs[i])
    return dict(seed=seed,bank=[stack.low.size,stack.high.size,raw.size,wide.size],total=total,aligned=aligned,partial=partial,
        passes=bool(l[0]<=.85*min(l[1],l[4]) and a[0]>=.75 and aligned[1][0]>=.85),
        specific=bool(l[0]<=.9*min(l[2],l[3],l[5])),examples=[example(i) for i in [0,1,loss[:,0].argmax(),(loss[:,4]-loss[:,0]).argmax()]])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33400,33420)],default=lambda x:x.tolist(),allow_nan=False))
