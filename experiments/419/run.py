from banks import *
from pm7.choice_v1 import choose,teach
from corpus import corpus
from pm7.channel_v1 import scale,means,trace
from pm7.hierarchy_v1 import Unit
from pm7.complement_v1 import directions,training
here=Path(__file__).resolve().parent

def read(arrays,target,idx,n,examples,key):
    weights=[];out=[]
    for a in arrays+[np.empty((len(idx),0))]:
        X,_,_=scale(a,n);w=fit(X[:n],target[idx[:n]])
        weights.append(w);out.append(X[n:]@w)
        for e in examples:e.setdefault(key+'Inputs',[]).append(X[np.searchsorted(idx,e['t'])])
    pred=np.stack(out,1)
    for e in examples:
        e[key+'Pred']=pred[np.searchsorted(idx[n:],e['t'])];e[key+'Truth']=target[e['t']]
    return weights,(pred-target[idx[n:],None])**2

def sample(g,y,t,state,maps):
    mu,mz,sz,basis=state
    x,z=training(g,y,np.array([t]))
    return dict(private=g[t],sent=[g[t]@w for w in maps],input=x[0]-mu,pred=(x[0]-mu)@maps[1],target=((z[0]-mz)/sz)@basis)

def score(loss):
    s=loss.mean(0)
    return dict(loss=loss,score=s,gain=(s[-1]-s)/(s[-1]-s[-2]))

def run(seed,motion):
    frames,vel,d,_,_=world(seed)
    if motion:
        x,y=frames[:-1],frames[1:];truth=d[:,None];k=1
        idx=np.r_[8192:12256,12288:16352];n=4064
    else:
        x,y,b,vel=probes(np.random.default_rng([seed,414]),d)
        x,y=x.transpose(1,0,2),y.transpose(1,0,2);k=8;truth=np.column_stack([d,b])
        idx=np.r_[6144:10232,10240:16376];n=4088
    rec=[int(idx[n]),int(idx[n+512]),14500,16128]
    examples=[dict(t=t,x=x[t*k],y=y[t*k],pred=[],units=[]) for t in rec]
    streams=[[] for _ in range(4)];weights=[];teachers=[]
    for j in range(8):
        a=x[:,j];b=y[:,j];p=Unit(a.shape[1],b.shape[1],1)
        rows=[p.observe(a[i:i+64],b[i:i+64]) for i in range(0,len(a),64)]
        g=np.vstack([v[2] for v in rows]);q=np.vstack([v[3] for v in rows])
        maps,state=directions(g,b,1024,2048*k,2,[seed,415,j])
        a0=vel[2048:4096,j]
        w,info=teach(g.reshape(len(d),k,-1).mean(1)[2048:4096],np.column_stack([a0,a0*a0]))
        teachers.append(info);maps=[*maps[:2],w,maps[-1]]
        weights.append(maps)
        for e in examples:
            t=e['t']*k;e['pred'].append(q[t]);e['units'].append(sample(g,b,t,state,maps))
        for s,w in zip(streams,maps):s.append((g@w).reshape(len(d),k,-1).mean(1))
    streams=[np.stack(s,1) for s in streams]
    picks,decisions=choose([v.reshape(len(d),-1) for v in streams[:2]],vel,np.arange(2048,4096),np.arange(4096,6144),seed)
    lw,ll=read([s[idx].reshape(len(idx),-1) for s in streams],vel,idx,n,examples,'local')
    arrays=[]
    for s in streams:
        a,b=np.split(s.reshape(len(d),-1),2,1)
        arrays.append(means((a[:,:,None]*b[:,None,:]).reshape(len(d),-1),8,idx))
    w,l=read(arrays,truth,idx,n,examples,'task')
    return dict(picks=picks,decisions=decisions,teachers=teachers,seed=seed,examples=examples,weights=w,localWeights=lw,maps=weights,**score(np.concatenate([ll.mean(2)[:,:,None],l],2)))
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
    train=span(90,120);test=np.concatenate(tests);idx=np.r_[train,test];n=len(train)
    maps,state=directions(g,y,8184,cut,4,415)
    tr=span(60,75);va=span(75,90)
    short=means(g,8,np.arange(7,len(g)))
    z8=np.vstack([np.zeros((7,g.shape[1])),short])
    picks,decisions=choose([z8@v for v in maps[:2]],Y[:,:4],tr,va,415)
    teacher,info=teach(z8[tr],Y[tr,:4])
    maps=[*maps[:2],teacher,maps[-1]]
    examples=[dict(t=t,local=local[t],unit=sample(g,y,t,state,maps)) for t in rec]
    arrays=[np.column_stack([means(g,k,idx)@w for k in [8,64]]) for w in maps]
    w,l=read(arrays,Y,idx,n,examples,'task')
    r=score(l.reshape(len(test),5,3,4).mean(3))
    return dict(picks=picks,decisions=decisions,teachers=[info],examples=examples,maps=maps,weights=w,passed=np.all(r['gain']>=[.75,.60,.60],1),viable=bool(np.all(r['score'][3]<=.95*r['score'][4])),**r)
def paired(i):
    rows=[run(41600+i,True),run(41400+i,False)]
    valid=all(np.all(r['score'][3]<=.8*r['score'][4]) for r in rows)
    def gate(r,i):return bool(r['gain'][i,0]>=.8 and np.all(r['gain'][i,1:]>=.7))
    def passes(i):return bool(valid and all(gate(r,r['picks'][i] if i<2 else 2) for r in rows))
    return dict(seed=i,rows=rows,viable=valid,passes=passes(0),shuffled=passes(1),taught=passes(2))
if __name__=='__main__':
    t=text_run();rows=[paired(i) for i in range(20)];rows[0]['text']=t
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
