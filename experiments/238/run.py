from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def tick(x,u):
    move=x & ~np.roll(x,-1,axis=-1) & u
    return (x & ~move)|np.roll(move,1,axis=-1),move
def stream(seed):
    r=np.random.default_rng(seed);x=np.arange(128)<48;r.shuffle(x)
    for i in range(256):x,_=tick(x,r.random(128)<.8)
    frames=[x];moves=[]
    for u in r.random((10240,128)):
        x,m=tick(x,u<.8);frames.append(x);moves.append(m)
    f=np.array(frames);m=np.array(moves)
    assert np.all(f.sum(1)==48) and np.array_equal(m,f[:-1]&~f[1:]&np.roll(~f[:-1]&f[1:],-1,axis=1))
    p=m[:8192].sum()/(f[:8192]&~np.roll(f[:8192],-1,axis=1)).sum()
    return f,m,p
def examples(f,m,width=4,h=4):
    s=f[:-h:h].reshape(len(m)//h,-1,width)
    code=s@(2**np.arange(width-1,-1,-1))
    number=f[h::h].reshape(s.shape).sum(-1)
    flow=m[:,width-1::width].reshape(len(m)//h,h,-1).sum(1)
    assert np.array_equal(number,s.sum(-1)+np.roll(flow,1,axis=1)-flow)
    return code,s.sum(-1),flow,number
def group(x,features,k=5):
    n=int(x.max()+1);cnt=np.bincount(x.ravel()).astype(float)
    assert np.all(cnt>0)
    means=np.column_stack([np.bincount((x*5+v).ravel(),minlength=n*5).reshape(n,5)/cnt[:,None] for v in features])
    labels=np.arange(n)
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
def forecast(f,p,rng):
    s=np.repeat(f[:,None],16,axis=1);flow=0
    for _ in range(4):
        s,m=tick(s,rng.random(s.shape)<p);flow+=m[:,:,3::4]
    return flow.mean(1),s.reshape(len(s),16,-1,4).sum(3).mean(1)
def run(seed):
    f,m,p=stream(seed);x,c,y,z=examples(f,m);cut=2048;X=x[:cut];T=x[cut:]
    M=group(X,[v[:cut] for v in [c,z,np.roll(y,1,axis=1),y]])
    demo=np.arange(8);take=lambda v:v[demo,0]
    row=dict(seed=seed,rate=p,frames=f[8192:8224].reshape(8,4,128)[:,:,[*range(124,128),*range(8)]],inputs=np.column_stack([take(np.roll(T,1,axis=1)),take(T),take(np.roll(T,-1,axis=1))]),flow=take(y[cut:]),number=take(z[cut:]),models={})
    r=np.random.default_rng(seed+50000)
    for name,b in [('learned',M),('count',np.array([i.bit_count() for i in range(16)])),('random',r.permutation(M)),('detail',np.arange(16)),('mean',np.zeros(16,int)),('physics',None)]:
        if b is None:
            a,d=forecast(f[8192:-4:4],p,r);size=seen=0
        else:
            k=b.max()+1;pair,triple=contexts(b[x],k)
            a,i=lookup(pair[:cut],y[:cut],pair[cut:],k*k);d,j=lookup(triple[:cut],z[:cut],triple[cut:],k**3)
            size=k*k+k**3;seen=i+j
        row['models'][name]=dict(mapping=b,flow=take(a),number=take(d),size=size,seen=seen,flowMSE=np.mean((y[cut:]-a)**2),countMSE=np.mean((z[cut:]-d)**2))
    L,C,R,D=[row['models'][k] for k in ['learned','count','random','detail']]
    for b in [L,C]:b['near']=bool(all(b[k]<=1.15*D[k] for k in ('flowMSE','countMSE')))
    row['passed']=bool(L['near'] and L['flowMSE']<=.9*C['flowMSE'] and all(L[k]<R[k] for k in ('flowMSE','countMSE')))
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(13800,13820)],default=lambda x:x.tolist(),allow_nan=False))

