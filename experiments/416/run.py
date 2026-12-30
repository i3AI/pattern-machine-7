from banks import *
from pm7.unit_v2 import StreamUnit
from pm7.hierarchy_v1 import Unit
from pm7.channel_v1 import scale,means
from pm7.sampling_v1 import scheduled
here=Path(__file__).resolve().parent

def layer(x,y,k,start,cut,seed=None,check=False):
    p=Unit(x.shape[1],y.shape[1],k)
    f=StreamUnit(x.shape[1],y.shape[1],k,start,cut,seed)
    rows=[]
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        a,_,g,b=p.observe(x[sl],y[sl])
        h,q,r=f.observe(x[sl],y[sl])
        assert np.array_equal(b,q) and np.array_equal(g,r)
        rows.append((a,h if h is not None else np.zeros_like(a),b,g))
    a,h,b,g=map(np.vstack,zip(*rows))
    delta=None
    if check:
        ref=scheduled(g,y,start,cut,[],k,'every' if seed is None else 'random',seed)[0]
        delta=np.max(abs(h[cut:]-ref[cut:,:k]))
        assert delta<1e-7
    return a,h,b,delta

def parity():
    d=world(41400)[2];x,y,*_=probes(np.random.default_rng([41400,414]),d)
    return layer(x[0],y[0],1,1024,16384,[41400,415,0],True)[3]

def run(seed):
    frames,vel,dial,_,_=world(seed)
    x,y=frames[:-1],frames[1:]
    low=[layer(x[:,i],y[:,i],1,1024,2048,[seed,415,i]) for i in range(8)]
    streams=[np.column_stack([a[j] for a in low]) for j in (0,1)]
    streams.append(x[:,:,0]*y[:,:,1]-x[:,:,1]*y[:,:,0])
    idx=np.r_[8192:12256,12288:16352];n=4064
    rec=[12288,12800,14500,16351]
    examples=[dict(t=t,x=x[t],y=y[t],pred=[a[2][t] for a in low],messages=[v[t] for v in streams],upper=[]) for t in rec]
    def read(arrays,targets,key):
        weights=[];out=[]
        for z in arrays:
            X,_,_=scale(z,n);w=fit(X[:n],targets[idx[:n]])
            weights.append(w);out.append(X[n:]@w)
            for e in examples:e.setdefault(key+'Inputs',[]).append(X[np.searchsorted(idx,e['t'])])
        pred=np.stack(out,1)
        for e in examples:
            e[key+'Pred']=pred[e['t']-12288];e[key+'Truth']=targets[e['t']]
        return weights,(pred-targets[idx[n:],None])**2
    empty=np.empty((len(idx),0))
    lw,ll=read([v[idx] for v in streams]+[empty],vel,'local')
    arrays=[];delta=None
    for i,v in enumerate(streams):
        a,h,b,err=layer(v[2048:,:4],v[2048:,4:],4,128,4096,check=i==1 and seed==41600)
        if err is not None:delta=err
        for m in [a,h]:arrays.append(np.column_stack([means(m,k,idx-2048) for k in [8,64]]))
        for e in examples:e['upper'].append(b[e['t']-2048])
    history=y[idx[:,None]-np.arange(8)].reshape(len(idx),-1)
    w,l=read(arrays+[history,empty],np.column_stack([dial,np.roll(dial,-32)]),'task')
    s=l.mean(0);ls=ll.mean((0,2))
    gates=[np.all(s[3]<=.8*s[7]),np.all(s[3]<=1.25*s[4]+.01),ls[3]-ls[1]>=.8*(ls[3]-ls[2])]
    return dict(seed=seed,delta=delta,examples=examples,weights=w,localWeights=lw,loss=l,localLoss=ll.mean(2),score=s,localScore=ls,gates=gates,passes=bool(all(gates)),viable=bool(np.all(s[4]<=.8*s[7]) and ls[2]<=.6*ls[3]),beats=bool(np.all(s[3]<=.9*s[6])))
if __name__=='__main__':
    gap=parity();rows=[run(i) for i in range(41600,41620)]
    rows[0]['probeDelta']=gap
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
