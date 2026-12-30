from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'239/run.py'))
def group(x,features,k):
    cnt=np.bincount(x.ravel()).astype(float);means=features.copy()
    labels=np.arange(len(cnt))
    while len(cnt)>k:
        d=((means[:,None]-means[None,:])**2).sum(2)/(1/cnt[:,None]+1/cnt[None,:]);np.fill_diagonal(d,np.inf)
        i,j=sorted(np.unravel_index(d.argmin(),d.shape))
        means[i]=(means[i]*cnt[i]+means[j]*cnt[j])/(cnt[i]+cnt[j]);cnt[i]+=cnt[j]
        cnt=np.delete(cnt,j);means=np.delete(means,j,axis=0)
        labels[labels==j]=i;labels[labels>j]-=1
    return labels
def fit(x,y,z,n,width):
    ids,ix=np.unique(x,return_inverse=True)
    H=[]
    for v in [z,np.roll(y,1,axis=1),y]:
        h=np.bincount((ix*(width+1)+v).ravel(),minlength=len(ids)*(width+1)).reshape(len(ids),-1)
        H.append(h/h.sum(1,keepdims=True))
    groups=group(ix,np.column_stack(H),8)
    assignment=np.array([min(range(len(ids)),key=lambda j:int(i^ids[j]).bit_count()) for i in range(n)])
    assert np.array_equal(assignment[ids],np.arange(len(ids)))
    return groups[assignment],len(ids)
def pair(b):
    j=np.arange(256);return 8*b[j//16]+b[j%16]
def physics(f,p,rng):
    s=np.repeat(f[:-8:8,None],16,axis=1);flow=0
    for _ in range(8):
        s,m=a['tick'](s,rng.random(s.shape)<p);flow+=m[:,:,7::8]
    return flow.mean(1),s.reshape(len(s),16,-1,8).sum(3).mean(1)
def run(seed):
    f,m,p=a['stream'](seed);g,u,_=a['stream'](seed+40000,72,2048)
    l,_,fy,fz=a['examples'](f[:8193],m[:8192]);lo,n=fit(l,fy,fz,16,4)
    X,_,Y,Z=a['examples'](f[:8193],m[:8192],8,8)
    assert np.array_equal(pair(lo)[X],8*lo[l[::2,::2]]+lo[l[::2,1::2]])
    rng=np.random.default_rng(seed+60000);shuf=rng.permutation(lo)
    methods={}
    for name,b in [('repeat',pair(lo)),('direct',np.arange(256)),('random',pair(shuf))]:
        upper,s=fit(b[X],Y,Z,int(b.max()+1),8)
        methods[name]=upper[b],s*s+(n*n if name!='direct' else 0)
    methods.update(count=(np.array([i.bit_count() for i in range(256)]),0),pair=(pair(lo),n*n),physics=(None,0))
    row=dict(seed=seed,lower=lo,shuffled=shuf,rate=p)
    for tag,F,M in [('same',f[8192:],m[8192:]),('shift',g,u)]:
        x,c,y,z=a['examples'](F,M,8,8);take=lambda v:v[:8,0]
        data=dict(flow=take(y),number=take(z),frames=F[:65][:,[*range(120,128),*range(16)]],inputs=np.column_stack([take(np.roll(x,1,axis=1)),take(x),take(np.roll(x,-1,axis=1))]),models={})
        for name,(b,cost) in methods.items():
            if b is None:
                q,d=physics(F,p,rng);size=seen=0;missing=[0.,0.]
            else:
                k=b.max()+1;pair0,tri=a['contexts'](b[X],k);r,t=a['contexts'](b[x],k)
                q,i=a['lookup'](pair0,Y,r,k*k);d,j=a['lookup'](tri,Z,t,k**3)
                size=k*k+k**3;seen=i+j
                missing=[(~np.isin(e,h)).mean() for e,h in [(r,pair0),(t,tri)]]
            data['models'][name]=dict(mapping=b,flow=take(q),number=take(d),size=size,seen=seen,missing=missing,cost=cost,flowMSE=np.mean((y-q)**2),countMSE=np.mean((z-d)**2))
        row[tag]=data
    b=row['same']['models'];r=b['repeat'];keys=['flowMSE','countMSE']
    row['near']=bool(all(row[tag]['models']['repeat'][k]<=1.1*row[tag]['models']['direct'][k] for k in keys for tag in ('same','shift')))
    row['pass']=bool(row['near'] and all(r[k]<=1.15*b['pair'][k] for k in keys) and r['flowMSE']<=.9*min(b['count']['flowMSE'],b['random']['flowMSE']) and r['seen']*4<=b['pair']['seen'])
    row['advantage']=bool(row['near'] and (r['cost']*4<=b['direct']['cost'] or r['flowMSE']<=.9*b['direct']['flowMSE']))
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(14000,14020)],default=lambda x:x.tolist(),allow_nan=False))

