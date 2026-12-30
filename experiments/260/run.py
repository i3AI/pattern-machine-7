from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
P=list(base['worlds']())[2][1];B=P.mean(1);S=np.arange(64)
assert np.allclose(B.sum(0),1)
truth=P@B@B@B
def proj(m):
    same=(S[:,None]&m)==(S&m)
    return same/same.sum(1,keepdims=True)
def chain(ms):
    X=proj(ms[0])@P.reshape(64,-1)
    X=X.reshape(P.shape)
    for m in ms[1:]:X=X@proj(m)@B
    return X
def direct(m):return (proj(m)@truth.reshape(64,-1)).reshape(P.shape)
def info(q):
    assert np.allclose(q.sum(2),1)
    return dict(loss=float(((q-truth)**2).sum(2).mean()),maxerr=float(abs(q-truth).max()),exact=bool(np.allclose(q,truth,atol=1e-10,rtol=0)))
needs=[3,7,14,28];fixed=31
assert np.bitwise_or.reduce(needs)==fixed
for i in S:
    for a in range(2):
        t=S>>4==i%4;v=((S>>3)&1)==((i&1)^a)
        assert np.allclose(truth[i,a],t*np.where(v,.8,.2)/8)
tests=[]
for m in range(64):
    case=dict(mask=m,bits=m.bit_count(),direct=info(direct(m)),fixed=info(chain([m]*4)),cuts=[info(chain([m if i==j else 63 for i in range(4)])) for j in range(4)])
    for k,required in zip([case['direct'],case['fixed'],*case['cuts']],[3,fixed,*needs]):
        assert k['exact']==(m&required==required)
    tests.append(case)
models={}
def record(name,ms,q):
    models[name]=dict(masks=ms,prob=q,**info(q))
for h in range(7):
    for k in ['direct','fixed']:
        m=min((r for r in tests if r['bits']==h),key=lambda r:r[k]['loss'])['mask']
        record(k+str(h),[m] if k=='direct' else [m]*4,direct(m) if k=='direct' else chain([m]*4))
for key,ms in [('timed',needs),('omit',[3,6,12,24])]:record(key,ms,chain(ms))
assert models['timed']['exact'] and not models['omit']['exact']
out=dict(seed=0,tests=tests,models=models,truth=truth,signatures=[len(np.unique(S&m)) for m in [*needs,fixed]],fixed3=models['fixed3']['exact'],direct2=models['direct2']['exact'],timed=models['timed']['exact'])
(here/'results.json').write_text(json.dumps([out],default=lambda x:x.tolist(),allow_nan=False))
