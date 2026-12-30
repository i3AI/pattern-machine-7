import numpy as np,runpy
a=runpy.run_path(__file__.replace('check.py','run.py'))
infer=runpy.run_path(__file__.replace('157/check.py','154/run.py'))['infer'];r=np.random.default_rng(8844)
x=r.integers(32,size=900);v=r.integers(2,size=len(x));test=np.arange(32,64)
m=[r.integers(i,size=64) for i in [1,2,4,8,16,32,64]]
p,w=a['predict'](m,x,v,test,'recent')
for i in range(len(x)):
    cut=slice(max(0,i-32),i)
    pp,ll=map(np.array,zip(*(infer(g,x[cut],v[cut],test) for g in m)))
    ww=np.exp(ll-ll.max());ww/=ww.sum()
    assert np.max(abs(ww-w[i]))<1e-10 and np.max(abs(ww@pp-p[i]))<1e-10
print('900 windows agree')
