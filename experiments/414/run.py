from banks import *
from pm7.channel_v1 import means,scale,fit
from pm7.streaming_v1 import transmit
from pm7.hierarchy_v1 import Unit
here=Path(__file__).resolve().parent

def layer(x,y,k):
    net=Unit(x.shape[1],y.shape[1],k)
    parts=[net.observe(x[i:i+64],y[i:i+64]) for i in range(0,len(x),64)]
    return [np.vstack([p[j] for p in parts]) for j in (0,2,3)]

def bridge(g,y,sel,rec,k):
    a,_,_,examples=transmit(g,y,sel,rec,k=k)
    for t,e in examples.items():
        e['sent']=a[t-7:t+1,:k].mean(0)
        for name in ['maps','bases','targets']:e[name]=e[name][0]
    return a[:,:k],examples

def run(seed):
    d=world(seed)[2];x,y,b,amp=probes(np.random.default_rng([seed,414]),d)
    rec=[10247,12295,14500,16128];early=[t*8+7 for t in rec]
    samples=[dict(t=t,lower=[],upper=[]) for t in rec]
    codes=[[],[]]
    for xx,yy in zip(x,y):
        p,g,forecast=layer(xx,yy,1)
        f,ex=bridge(g,yy,np.arange(1031,16384-128,8),early,1)
        for out,v in zip(codes,[p,f]):out.append(v.reshape(-1,8).mean(1))
        for e,q in zip(samples,early):e['lower'].append(dict(x=xx[q],y=yy[q],p=forecast[q],projection=ex[q]))
    m=[np.column_stack(v) for v in codes]
    Y=np.column_stack([np.roll(v,-h) for v in [d,b] for h in [0,1,4,8]])
    idx=np.r_[6144:10232,10240:16376];n=4088
    def read(arrays,truth,key):
        weights=[];pred=[]
        for j,v in enumerate(arrays):
            X,_,_=scale(v,n);w=fit(X[:n],truth[idx[:n]])
            weights.append(w);pred.append(X[n:]@w)
            for e in samples:e.setdefault(key+'Inputs',[]).append(X[np.searchsorted(idx,e['t'])])
        out=np.stack(pred,1)
        for e in samples:
            e[key+'Pred']=out[e['t']-10240]
            e[key+'Truth']=truth[e['t']]
        loss=((out-truth[idx[n:],None])**2).reshape(len(out),len(arrays),2,4).mean(3)
        return weights,loss,loss.mean(0)
    empty=np.empty((len(idx),0))
    lw,ll,ls=read([z[idx] for z in m]+[empty],amp,'local')
    arrays=[]
    def context(v):return np.column_stack([means(v,k,idx-2048) for k in [8,64]])
    for j,z in enumerate(m):
        xx,yy=z[2048:,:4],z[2048:,4:]
        p,g,forecast=layer(xx,yy,4)
        f,ex=bridge(g,yy,np.arange(128,4096-128),[t-2048 for t in rec],4)
        for e in samples:
            q=e['t']-2048
            e['upper'].append(dict(x=xx[q],y=yy[q],p=forecast[q],projection=ex[q]))
        arrays.extend([context(p),context(f)])
        if j==0:raw=context(g)
    w,l,s=read(arrays+[raw,empty],Y,'task')
    gain=(s[5]-s)/(s[5]-s[4]);lg=(ls[2]-ls[1])/(ls[2]-ls[0])
    viable=bool(np.all(s[4]<=.95*s[5]));passed=np.all(gain>=[.75,.6],1)&viable
    return dict(seed=seed,examples=samples,weights=w,localWeights=lw,loss=l,localLoss=ll,score=s,localScore=ls,gain=gain,localGain=lg,viable=viable,passed=passed,passes=bool(passed[3]),local=bool(min(lg)>=.8))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(41400,41420)],default=lambda x:x.tolist(),allow_nan=False))
