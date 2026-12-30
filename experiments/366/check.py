"""Compare source variables directly, then verify the unified design matrix."""
from pathlib import Path
import sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from worlds import flight,sound,panel
from pm7.common_v1 import Common,products
from pm7.phase_v1 import fit

def sample(i,seed,stop):
    p=here.parent/str(i)/'run.py'
    src=p.read_text().split(stop)[0]+'    return locals()\n'
    ns=dict(__file__=str(p))
    exec(compile(src,str(p),'exec'),ns)
    return ns['run'](seed)
def check(data,x,a,y,b=None):
    p,q,t=data
    pp=p.reshape(-1,9,5)
    assert np.array_equal(pp[:,:x.shape[1],-1],x)
    assert np.array_equal(pp[:,-1,:a.shape[1]],a)
    assert np.array_equal(t,y)
    if b is not None:assert np.array_equal(q[:,:8],b)

for seed in range(36600,36620):
    tr,te,goal,land=flight(seed)
    obj=sample(365,seed,'    cost=')
    assert np.array_equal(obj['goal'],goal) and np.array_equal(obj['actual'],land)
    for name,_,data in te:
        check(data,np.repeat(np.column_stack([obj['p'],obj['q']]),9,0),obj['a'].reshape(-1,2),obj['near' if name=='Near' else 'z'].reshape(-1,2))
    obj=sample(365,seed,'    assert one.n')
    for name,method in [('Near','one'),('Far','far')]:
        p,_,y=tr[name];h=p.reshape(-1,9,5)
        old=np.column_stack([h[:,:4,-1],np.ones(len(p)),h[:,-1,:2]])
        assert np.allclose(fit(old,y),obj[method].w)
    st,se=sound(seed+100000)
    obj=sample(356,seed+100000,'    a=products')
    for data,sl in [(st['Sound'],obj['practice'][0]),(se[0][2],obj['tests'][0])]:
        check(data,obj['x'][sl],obj['sound'][sl],obj['y'][sl,None],obj['z'][sl])
    pt,pe=panel(seed+200000)
    obj=sample(352,seed+200000,'    R=')
    for j,name in enumerate('AB'):
        for data,sl in [(pt[name],slice(j*4096,(j+1)*4096)),(pe[2*j][2],slice(8192,12288)),(pe[2*j+1][2],slice(12288,None))]:
            check(data,obj['x'][sl],obj['f'][sl],obj['y'][sl,j,None])
    if seed==36600:
        net=Common(seed)
        for key,(p,b,y) in {**tr,**st,**pt}.items():
            net.update(key,p,b,y)
            assert np.allclose(net.tasks[key].W.ravel(),fit(products(p,b),y).ravel())
print('20 generator sets and dense solve matched')
