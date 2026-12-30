from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
p=runpy.run_path(str(here.parent/'240/run.py'));a=p['a']
def getstream(seed):
    rng=np.random.default_rng(seed);x=rng.permutation(128)<48;blocks=[]
    for _ in range(256):x,_=a['tick'](x,rng.random(128)<.8)
    for i in range(16):
        if i==6:x[rng.choice(np.flatnonzero(~x),24,replace=False)]=True
        if i==12:x[rng.choice(np.flatnonzero(x),24,replace=False)]=False
        F=[x.copy()];M=[]
        for u in rng.random((2048,128)):
            x,m=a['tick'](x,u<.8);M.append(m);F.append(x)
        F=np.array(F);M=np.array(M)
        assert np.array_equal(M,F[:-1]&~F[1:]&np.roll(~F[:-1]&F[1:],-1,axis=1))
        blocks.append((*a['examples'](F,M),*a['examples'](F,M,8,8),F[:9][:,[*range(120,128),*range(16)]]))
    return blocks
def train(data,low=None,b=None):
    l,_,fy,fz,X,C,Y,Z=data
    if b is None:
        if low is None:low=p['fit'](l,fy,fz,16,4)[0]
        pair=p['pair'](low);b=p['fit'](pair[X],Y,Z,64,8)[0][pair]
    k=b.max()+1
    tables=[];seen=0
    for h,v,width in zip(a['contexts'](b[X],k),(Y,Z),(k*k,k**3)):
        t,n=a['lookup'](h,v,np.arange(width),width);tables.append(t);seen+=n
    return low,b,tables,seen
def score(model,data):
    lo,b,tables,seen=model
    x,c,y,z=data[4:8]
    q,d=[t[h] for t,h in zip(tables,a['contexts'](b[x],b.max()+1))]
    err=np.array([np.mean((q-y)**2),np.mean((d-z)**2)])
    return dict(error=err,total=err.sum(),seen=seen,codes=b[x[0,[-1,0,1]]],flow=q[0,0],number=d[0,0])
def run(seed):
    blocks=getstream(seed);out=[];chosen='fresh'
    for i in range(4,16):
        data=[np.concatenate(v) for v in zip(*blocks[i-2:i])][:8]
        fresh=train(data)
        if i==4:fixed=fresh
        models=dict(fixed=fixed,update=train(data,b=fixed[1]),upper=train(data,low=fixed[0]),fresh=fresh,count=train(data,b=np.array([i.bit_count() for i in range(256)])))
        if i==4:assert all(np.array_equal(models[k][1],fixed[1]) for k in ('update','upper'))
        results={k:score(m,blocks[i]) for k,m in models.items()}
        results['recall']=results[chosen]
        x,c,y,z,F=blocks[i][4:]
        out.append(dict(models=results,choice=chosen,flow=y[0,0],number=z[0,0],frames=F,inputs=x[0,[-1,0,1]],lower=fixed[0],newLower=fresh[0]))
        chosen='fixed' if results['fixed']['total']<=results['fresh']['total'] else 'fresh'
    def avg(k,s,t,col='total'):return np.mean([r['models'][k][col] for r in out[s:t]],axis=0)
    same=all(np.all(avg('upper',i,j,'error')<=1.1*avg('fresh',i,j,'error')) for i,j in [(6,8),(10,12)])
    return dict(seed=seed,steps=out,reuse=bool(same and avg('upper',6,8)<=.9*min(avg(k,6,8) for k in ('update','count'))),retrieval=bool(avg('recall',8,10)<=.9*avg('fresh',8,10) and avg('recall',0,12)<=1.05*avg('fresh',0,12)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(14200,14220)],default=lambda x:x.tolist(),allow_nan=False))

