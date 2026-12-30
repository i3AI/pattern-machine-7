from banks import *
from pm7.unit_v2 import StreamUnit
from pm7.hierarchy_v1 import Unit
from pm7.channel_v1 import scale,means
from pm7.peer_v1 import Peer
here=Path(__file__).resolve().parent

def run(seed,motion):
    frames,vel,d,_,_=world(seed)
    if motion:
        x,y=frames[:-1],frames[1:];truth=d[:,None];k=1
        idx=np.r_[8192:12256,12288:16352];n=4064
    else:
        x,y,b,vel=probes(np.random.default_rng([seed,414]),d)
        x,y=x.transpose(1,0,2),y.transpose(1,0,2);k=8;truth=np.column_stack([d,b])
        idx=np.r_[6144:10232,10240:16376];n=4088
    rec=[int(idx[n]),int(idx[n+512]),14500,int(idx[-1])]
    examples=[dict(t=t,x=x[t*k],y=y[t*k],pred=[],upper=[]) for t in rec]
    arrays=[]
    for j in range(8):
        dim=x.shape[-1],y.shape[-1]
        p=Unit(*dim,1);f=StreamUnit(*dim,1,1024,2048*k,[seed,415,j])
        blocks=[]
        for i in range(0,len(x),64):
            sl=slice(i,i+64);a=x[sl,j];z=y[sl,j]
            u,_,g,q=p.observe(a,z);v,_,_=f.observe(a,z)
            blocks.append(np.column_stack([u,np.zeros_like(u) if v is None else v,g,q]))
        z=np.vstack(blocks)
        for e in examples:e['pred'].append(z[e['t']*k,6:])
        arrays.append(z[:,:6].reshape(-1,k,6).mean(1))
    raw=np.stack(arrays,1);g=raw[:,:,2:]
    streams=[]
    for shift in [0,512]:
        router=Peer();z=np.zeros((len(d),8))
        for i in range(512,len(d),64):
            for e in examples:
                if i<=e['t']<i+64:e.setdefault('maps',[]).append(router.direction.copy())
            z[i:i+64]=router.step(g[i:i+64],g[i-shift:i-shift+64])
        streams.append(z)
    streams.extend([raw[:,:,0],raw[:,:,1]])
    for e in examples:
        e['private']=g[e['t']];e['messages']=[z[e['t']] for z in streams]
    def read(inputs,target,key):
        weights=[];out=[]
        for a in inputs+[np.empty((len(idx),0))]:
            X,_,_=scale(a,n);w=fit(X[:n],target[idx[:n]])
            weights.append(w);out.append(X[n:]@w)
            for e in examples:e.setdefault(key+'Inputs',[]).append(X[np.searchsorted(idx,e['t'])])
        pred=np.stack(out,1)
        for e in examples:
            e[key+'Pred']=pred[e['t']-idx[n]];e[key+'Truth']=target[e['t']]
        return weights,(pred-target[idx[n:],None])**2
    lw,ll=read([v[idx] for v in streams],vel,'local')
    features=[]
    for v in streams:
        f=StreamUnit(4,4,4,128,4096);msgs=[]
        for i in range(2048,len(d),64):
            h,p,_=f.observe(v[i:i+64,:4],v[i:i+64,4:])
            msgs.append(h if h is not None else np.zeros((64,4)))
            for e in examples:
                if i<=e['t']<i+64:e['upper'].append(p[e['t']-i])
        features.append(np.column_stack([means(np.vstack(msgs),q,idx-2048) for q in [8,64]]))
    w,l=read(features,truth,'task')
    log=np.concatenate([ll.mean(2)[:,:,None],l],2);s=log.mean(0)
    return dict(seed=seed,score=s,examples=examples,weights=w,localWeights=lw,loss=log)
def paired(i):
    rows=[run(41600+i,True),run(41400+i,False)]
    m=rows[0]['score'];s=np.column_stack([r['score'] for r in rows])
    gates=(s[4]-s[0]>=.8*(s[4]-s[2]))
    return dict(seed=i,rows=rows,gates=gates,passes=bool(gates.all() and np.all(m[0]<=.8*m[3])),paired=bool(np.all(m[0]<=.9*m[1])),viable=bool(np.all(s[2]<=s[4]*[.7,.8,.7,.8,.8])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([paired(i) for i in range(20)],default=lambda x:x.tolist(),allow_nan=False))
