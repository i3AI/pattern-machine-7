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

from pm7.sampling_v1 import scheduled
modes=['end','random','every']
def sample(g,y,start,cut,rec,k,mode,seed):
    a,_,history,ex=scheduled(g,y,start,cut,rec,k,mode,seed)
    for t,e in ex.items():
        e['sent']=a[t-7:t+1,:k].mean(0)
        for name in ['maps','bases','targets']:e[name]=e[name][0]
    return a[:,:k],ex,history[-1][1]

def run(seed):
    d=world(seed)[2];x,y,b,amp=probes(np.random.default_rng([seed,414]),d)
    rec=[10247,12295,14500,16128];early=[t*8+7 for t in rec]
    samples=[dict(t=t,lower=[],upper=[]) for t in rec]
    codes=[[] for _ in range(4)];counts=[]
    for j,(xx,yy) in enumerate(zip(x,y)):
        p,g,forecast=layer(xx,yy,1)
        codes[0].append(p.reshape(-1,8).mean(1))
        for e,q in zip(samples,early):e['lower'].append(dict(x=xx[q],y=yy[q],p=forecast[q],projections=[]))
        for h,mode in enumerate(modes):
            a,ex,count=sample(g,yy,1024,16384,early,1,mode,[seed,415,j])
            codes[h+1].append(a.reshape(-1,8).mean(1))
            if not j:counts.append(count)
            for e,q in zip(samples,early):e['lower'][-1]['projections'].append(ex[q])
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
        arrays.append(context(f))
        if j==0:raw=context(g)
    w,l,s=read(arrays+[raw,empty],Y,'task')
    gain=(s[5]-s)/(s[5]-s[4]);lg=(ls[4]-ls[:4])/(ls[4]-ls[0])
    viable=bool(np.all(s[4]<=.95*s[5]));passed=np.all(gain>=[.75,.6],1)&viable
    joint=passed[:4]&np.all(lg>=.8,1)
    return dict(seed=seed,examples=samples,weights=w,localWeights=lw,loss=l,localLoss=ll,score=s,localScore=ls,gain=gain,localGain=lg,viable=viable,passed=passed,joint=joint,counts=counts)

from corpus import corpus
from pm7.channel_v1 import trace
def text_run():
    z,ends=corpus(False);cut=int(ends[59]//64*64)
    a=((z>=65)&(z<=90))|((z>=97)&(z<=122));b=(z>=48)&(z<=57);c=((z>=9)&(z<=13))|(z==32)
    sums=np.vstack([np.zeros(4),np.cumsum(np.column_stack([a,b,c,~(a|b|c)]),0)])
    Y=np.zeros((len(z),8));t=np.arange(1,len(z)-127)
    Y[t-1]=np.column_stack([(sums[t+8]-sums[t])/8,(sums[t+128]-sums[t+64])/64])
    up=(z>=65)&(z<=90);lo=(z>=97)&(z<=122);nl=z==10
    extra=np.vstack([np.zeros(4),np.cumsum(np.column_stack([up,lo,nl,~(up|lo|nl)]),0)])
    Y=np.column_stack([Y,np.zeros((len(z),4))])
    Y[t-1,8:]=(extra[t+48]-extra[t+16])/32
    def span(i,j):return np.arange((ends[i-1]+7)//8*8,min(ends[j-1]-128+1,len(z)//512*512+1),8)-1
    tests=[span(i,i+10) for i in range(120,200,10)]
    rec=[int(x[0]) for x in tests];y=np.unpackbits(z[:,None],axis=1).astype(float)*2-1
    g,l,f,local=trace(np.vstack([np.zeros(8),y[:-1]]),y,cut,rec)
    train=span(60,120);test=np.concatenate(tests);idx=np.r_[train,test];n=len(train)
    outs=[];inputs=[];weights=[];counts=[];states=[]
    signals=[]
    for mode in modes:
        v,ex,count=sample(g,y,8184,cut,rec,4,mode,415)
        signals.append(v);states.append(ex);counts.append(count)
    for v in signals+[g,np.empty((len(g),0))]:
        X,_,_=scale(np.column_stack([means(v,k,idx) for k in [8,64]]),n)
        w=fit(X[:n],Y[train]);weights.append(w);inputs.append(X[n:][np.searchsorted(test,rec)])
        outs.append(X[n:]@w)
    pred=np.stack(outs,1);err=((pred-Y[test,None])**2).reshape(len(test),5,3,4).mean(3)
    s=err.mean(0);gain=(s[4]-s)/(s[4]-s[3])
    def example(i,t):
        return dict(t=t,local=local[t],projections=[ex[t] for ex in states],target=Y[t],pred=pred[np.searchsorted(test,t)],inputs=[v[i] for v in inputs])
    return dict(weights=weights,examples=[example(i,t) for i,t in enumerate(rec)],score=s,loss=err,gain=gain,counts=counts,passed=np.all(gain>=[.75,.6,.6],1)&np.all(s[3]<=.95*s[4]))
if __name__=='__main__':
    rows=[run(i) for i in range(41400,41420)]
    rows[0]['text']=text_run()
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
