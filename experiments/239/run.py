from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def tick(x,u):
    move=x & ~np.roll(x,-1,axis=-1) & u
    return (x & ~move)|np.roll(move,1,axis=-1),move
def stream(seed,cars=48,length=10240):
    r=np.random.default_rng(seed);x=np.arange(128)<cars;r.shuffle(x)
    for i in range(256):x,_=tick(x,r.random(128)<.8)
    frames=[x];moves=[]
    for u in r.random((length,128)):
        x,m=tick(x,u<.8);frames.append(x);moves.append(m)
    f=np.array(frames);m=np.array(moves)
    assert np.all(f.sum(1)==cars) and np.array_equal(m,f[:-1]&~f[1:]&np.roll(~f[:-1]&f[1:],-1,axis=1))
    p=m[:8192].sum()/(f[:8192]&~np.roll(f[:8192],-1,axis=1)).sum()
    return f,m,p
def examples(f,m,width=4,h=4):
    s=f[:-h:h].reshape(len(m)//h,-1,width)
    code=s@(2**np.arange(width-1,-1,-1))
    number=f[h::h].reshape(s.shape).sum(-1)
    flow=m[:,width-1::width].reshape(len(m)//h,h,-1).sum(1)
    assert np.array_equal(number,s.sum(-1)+np.roll(flow,1,axis=1)-flow)
    return code,s.sum(-1),flow,number
def group(x,features,k):
    cnt=np.bincount(x.ravel()).astype(float);means=features.copy()
    labels=np.arange(16)
    while len(cnt)>k:
        d=((means[:,None]-means[None,:])**2).sum(2)/(1/cnt[:,None]+1/cnt[None,:]);np.fill_diagonal(d,np.inf)
        i,j=sorted(np.unravel_index(d.argmin(),d.shape))
        means[i]=(means[i]*cnt[i]+means[j]*cnt[j])/(cnt[i]+cnt[j]);cnt[i]+=cnt[j]
        cnt=np.delete(cnt,j);means=np.delete(means,j,axis=0)
        labels[labels==j]=i;labels[labels>j]-=1
    return labels
def contexts(z,k):
    pair=z*k+np.roll(z,-1,axis=1)
    return pair,np.roll(z,1,axis=1)*k*k+pair
def lookup(x,y,t,n):
    cnt=np.bincount(x.ravel(),minlength=n);v=np.bincount(x.ravel(),weights=y.ravel(),minlength=n)
    return np.divide(v,cnt,where=cnt>0,out=np.full(n,y.mean()))[t],np.count_nonzero(cnt)
def profiles(x,c,y,z):
    left=np.roll(y,1,axis=1)
    def hist(ix,v,n):
        return np.bincount((ix*5+v).ravel(),minlength=n*5).reshape(n,5)
    def mean(v):
        q=hist(x,v,16);return q/q.sum(1,keepdims=True)
    def cond(v,step):
        M=hist(x*16+np.roll(x,step,axis=1),v,256).reshape(16,16,5)
        return ((M+4*mean(v)[:,None,:])/(M.sum(2,keepdims=True)+4)).reshape(16,80)/4
    future=np.column_stack([mean(z),mean(left),mean(y)])
    return dict(present=np.column_stack([mean(c),future]),future=future,context=np.column_stack([future,cond(y,-1),cond(left,1)]))
def run(seed):
    f,m,_=stream(seed);g,u,_=stream(seed+40000,72,2048)
    X,C,Y,Z=examples(f[:8193],m[:8192])
    features=profiles(X,C,Y,Z);row=dict(seed=seed)
    for tag,F,M in [('same',f[8192:],m[8192:]),('shift',g,u)]:
        x,c,y,z=examples(F,M);take=lambda v:v[:8,0]
        data=dict(flow=take(y),number=take(z),frames=F[:32].reshape(8,4,128)[:,:,[*range(124,128),*range(8)]],inputs=np.column_stack([take(np.roll(x,1,axis=1)),take(x),take(np.roll(x,-1,axis=1))]),models={})
        def test(b):
            k=b.max()+1;p,q=contexts(b[X],k);s,t=contexts(b[x],k)
            a,i=lookup(p,Y,s,k*k);d,j=lookup(q,Z,t,k**3)
            return dict(mapping=b,flow=take(a),number=take(d),size=k*k+k**3,seen=i+j,flowMSE=np.mean((y-a)**2),countMSE=np.mean((z-d)**2))
        models=data['models'];models['count']=test(np.array([i.bit_count() for i in range(16)]));models['detail']=test(np.arange(16))
        for name,featureset in features.items():
            for k in [2,4,5,8,16]:
                d=models[name+str(k)]=test(group(X,featureset,k))
                d['near']=bool(all(d[j]<=1.15*models['detail'][j] for j in ['flowMSE','countMSE']))
                if k==16:assert d['flowMSE']==models['detail']['flowMSE'] and d['countMSE']==models['detail']['countMSE']
        row[tag]=data
    for k in ['future5','context5']:
        s=row['same']['models'];t=row['shift']['models']
        s[k]['pass']=bool(s[k]['near'] and s[k]['flowMSE']<=.9*s['count']['flowMSE'] and all(t[k][j]<=1.2*t['detail'][j] for j in ['flowMSE','countMSE']))
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(13900,13920)],default=lambda x:x.tolist(),allow_nan=False))

