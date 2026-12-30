from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'240/run.py'));a=prev['a']
def learn(f,m):
    x,_,y,z=a['examples'](f,m)
    low,_=prev['fit'](x,y,z,16,4)
    X,C,Y,Z=a['examples'](f,m,8,8)
    pair=prev['pair'](low)
    upper,_=prev['fit'](pair[X],Y,Z,64,8)
    return upper[pair],low,(X,C,Y,Z)
def run(seed):
    f,m,_=a['stream'](seed);g,u,p=a['stream'](seed+40000,72)
    old,lo,initial=learn(f[:8193],m[:8192]);new,ln,adapt=learn(g[:8193],u[:8192])
    x,c,y,z=a['examples'](g[8192:],u[8192:],8,8)
    take=lambda v:v[:8,0]
    row=dict(seed=seed,lower=lo,newLower=ln,rate=p,flow=take(y),number=take(z),frames=g[8192:8257][:,[*range(120,128),*range(16)]],inputs=np.column_stack([take(np.roll(x,1,axis=1)),take(x),take(np.roll(x,-1,axis=1))]),models={})
    def save(key,b,q,d,size,seen,**kw):
        row['models'][key]=dict(mapping=b,flow=take(q),number=take(d),size=size,seen=seen,flowMSE=np.mean((q-y)**2),countMSE=np.mean((d-z)**2),**kw)
    for name,b,data in [('fixed',old,initial),('relearn',new,adapt),('count',np.array([j.bit_count() for j in range(256)]),adapt),('update',old,adapt)]:
        X,C,Y,Z=data;k=int(b.max()+1);P,T=a['contexts'](b[X],k);s,t=a['contexts'](b[x],k)
        q,i=a['lookup'](P,Y,s,k*k);d,j=a['lookup'](T,Z,t,k**3)
        save(name,b,q,d,k*k+k**3,i+j)
    def refine(P,Y,s,q,n):
        h=(P*9+C).ravel();freq=np.bincount(h,minlength=n*9);sums=np.bincount(h,weights=Y.ravel(),minlength=n*9);ix=s*9+c
        return (sums[ix]+4*q)/(freq[ix]+4),np.count_nonzero(freq)
    r,ii=refine(P,Y,s,q,k*k);w,jj=refine(T,Z,t,d,k**3)
    save('detailCount',old,r,w,10*(k*k+k**3),i+j+ii+jj)
    current,used=a['lookup'](old[X],C,old[x],8);inflow=np.roll(q,1,axis=1)
    mixed=np.array([np.unique(C[old[X]==j]).size>1 for j in range(8)])
    row['mixed']=mixed.mean();row['raw']=take(c);row['estimated']=take(current);row['inflow']=take(inflow)
    save('balance',old,q,current+inflow-q,k*k+k,i+used)
    save('reveal',old,q,c+inflow-q,k*k,i)
    aa,dd=prev['physics'](g[8192:],p,np.random.default_rng(seed+60000))
    save('physics',None,aa,dd,0,0)
    M=row['models'];Q=M['update']
    row['keep']=bool(all(Q[l]<=min(.8*M['fixed'][l],1.1*M['relearn'][l]) for l in ['flowMSE','countMSE']))
    row['missing']=bool(any(M['detailCount'][l]<=.9*Q[l] for l in ['flowMSE','countMSE']))
    row['cheap']=bool(M['balance']['countMSE']<=1.05*Q['countMSE'] and 2*M['balance']['seen']<Q['seen'])
    row['rawHelps']=bool(M['reveal']['countMSE']<=.9*M['balance']['countMSE'])
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(14100,14120)],default=lambda x:x.tolist(),allow_nan=False))

