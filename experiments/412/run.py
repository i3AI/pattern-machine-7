from banks import *
from corpus import corpus
from pm7.hierarchy_v1 import Unit
from pm7.channel_v1 import trace,means,scale,fit
from pm7.placeholder_v1 import select
here=Path(__file__).resolve().parent

def finish(r):
    s=r['score'];gain=(s[6]-s)/(s[6]-s[5])
    return dict(r,gain=gain,timing=np.all(gain[:3]>=gain[3]+.1,1),viable=bool(np.all(s[5]<=.95*s[6])),passed=np.all(gain>=[.75,.6],1))

def text_run():
    z,ends=corpus(False);cut=int(ends[59]//64*64)
    a=((z>=65)&(z<=90))|((z>=97)&(z<=122));b=(z>=48)&(z<=57);c=((z>=9)&(z<=13))|(z==32)
    sums=np.vstack([np.zeros(4),np.cumsum(np.column_stack([a,b,c,~(a|b|c)]),0)])
    Y=np.zeros((len(z),8));t=np.arange(1,len(z)-127)
    Y[t-1]=np.column_stack([(sums[t+8]-sums[t])/8,(sums[t+128]-sums[t+64])/64])
    def span(i,j):return np.arange((ends[i-1]+7)//8*8,min(ends[j-1]-128+1,len(z)//512*512+1),8)-1
    tests=[span(i,i+10) for i in range(120,200,10)]
    rec=[int(x[0]) for x in tests];y=np.unpackbits(z[:,None],axis=1).astype(float)*2-1
    g,l,f,local=trace(np.vstack([np.zeros(8),y[:-1]]),y,cut,rec)
    r=evaluate(g,y,f,np.arange(8192,cut-127,8)-1,span(60,120),np.concatenate(tests),Y,411,rec)
    for e in r['examples']:e['local']=local[e['t']]
    return finish(dict(r,seed=411,counts=list(map(len,tests))))

def probe_run(seed):
    d=world(seed)[2];x,y,b=probes(np.random.default_rng([seed,411]),d)
    rec=[10240,12288,14500,16128]
    low=[Unit(4,1,1) for _ in range(8)]
    msgs=[];examples={}
    for i in range(0,len(d),64):
        sl=slice(i*8,(i+64)*8)
        rows=[net.observe(u[sl],v[sl]) for net,u,v in zip(low,x,y)]
        msgs.append(np.column_stack([a[0].reshape(64,8).mean(1) for a in rows]))
        for t in rec:
            if i<=t<i+64:examples[t]=dict(before=x[:,8*t],forecast=[a[3][(t-i)*8] for a in rows],truth=y[:,8*t])
    m=np.vstack(msgs);g,l,f,local=trace(m[:,:4],m[:,4:],6144,rec)
    Y=np.column_stack([np.roll(v,-h) for v in [d,b] for h in [0,1,4,8]])
    r=evaluate(g,m[:,4:],f,np.arange(1024,6016),np.arange(6144,10232),np.arange(10240,16376),Y,seed,rec)
    for e in r['examples']:e.update(local=local[e['t']],lower=examples[e['t']])
    return finish(dict(r,seed=seed))
def evaluate(g,y,fixed,selection,train,test,Y,seed,record):
    idx=np.r_[train,test];n=len(train)
    maps,mu,groups,bases=select(g,y,selection,412 if seed==411 else seed)
    raw=[means(g,k,idx) for k in (8,64)]
    codes=[[ (v-mu)@w for v in raw] for w in maps]+[[v@fixed for v in raw],raw,[np.empty((len(idx),0))]]
    outs=[];weights=[];inputs=[]
    for a in codes:
        x,_,_=scale(np.column_stack(a),n)
        w=fit(x[:n],Y[train])
        outs.append(x[n:]@w);weights.append(w);inputs.append(x[n:][np.searchsorted(test,record)])
    pred=np.stack(outs,1);err=((pred-Y[test,None])**2).reshape(len(test),len(codes),2,4).mean(3)
    score=err.mean(0)
    def example(i,t):
        k=np.searchsorted(test,t)
        observed=np.concatenate([(v[t+1+gap:t+1+gap+size].mean(0)-m)/s for (gap,size),group in zip([(0,8),(64,64)],groups) for v,(_,m,s) in zip([y,g],group)])
        return dict(observed=observed,targets=[observed@b for b in bases],t=int(t),target=Y[t],pred=pred[k],inputs=[a[i] for a in inputs],selectinput=raw[0][n+k]-mu,sent=[v[0][n+k] for v in codes[:4]])
    return dict(score=score,loss=err,weights=weights,maps=maps,bases=bases,examples=[example(i,t) for i,t in enumerate(record)])

if __name__=='__main__':
    rows=[text_run()]+[probe_run(i) for i in range(41100,41120)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
