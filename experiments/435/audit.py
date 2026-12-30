from run import *
import copy
R=json.load(open(here/'results.json'))
for r in R:
    l=np.array(r['log'])
    errors=l[:,2:29].reshape(-1,3,9)
    s=np.array([errors[l[:,0]==i][-128:].mean(0) for i in range(4)])
    assert np.allclose(s,r['score']) and np.allclose([errors[l[:,0]==i][:16].mean(0) for i in range(4)],r['early'])
    assert np.allclose([l[l[:,0]==i,-3:][-128:].mean(0) for i in range(4)],r['weight'])
    z=s[2:,2]
    gates=[any(a[0]<=.95*a[1] and a[0]<=.97*a[3] for a in z),np.max(s[2:,:,0]/s[2:,:,1])<=1.02,all(a[4]<=1.05*a[1] for a in z)]
    assert gates==r['gates'] and all(gates)==r['passes'] and r['viable']==any(min(a[2],a[6])<=.95*a[1] for a in z)
    assert r['both']==any(a[0]<=.98*min(a[1],a[2]) for a in s[2:,1]) and r['credit']==(np.min(z[:,0]/z[:,7])<=.97 and np.max(z[:,0]/z[:,7])<=1.02)
    for e in r['examples']:
        v=np.array(e['outputs']);a=np.array(e['axes'])
        assert np.allclose(((np.array(e['rules'])@a)*e['alpha']).sum(0),v[2]@a)
        for j,k in enumerate([1,4,8]):
            x=np.array(e['x'][j]);assert np.allclose(x,v[8,j])
            assert np.allclose(np.r_[1,x]@e['flat'][j],v[6,j])
            for _ in range(k):x=np.r_[1,x]@e['fast']
            assert np.allclose(x,v[1,j])
        for i,b,w in zip([0,3,4,7],[v[2],e['history'],-v[2],v[6,2]],e['weights']):
            assert np.allclose(v[i],v[1]+w*(b-v[1]))
    if r['seed']!=43200:continue
    initial,visits,_=base.stream(r['seed']);net=Lifetime(initial)
    for j,visit in enumerate(visits):
        for i,y in enumerate(visit):
            if i in (0,64,129):
                for t in [0,3,7]:
                    for k,lead in enumerate((1,4,8)):
                        later=y.copy();later[8*t+8-lead:]+=3.
                        a=copy.deepcopy(net).trial(y)[0]
                        b=copy.deepcopy(net).trial(later)[0]
                        assert np.array_equal(a[:,k,:t+1],b[:,k,:t+1])
            net.trial(y)
print('maximum regression delta',max(r['delta'] for r in R))
for k in ['viable','gates','passes','both','credit']:print(k,np.sum([r[k] for r in R],0))
for k in ['score','weight','early']:
 a=np.array([r[k] for r in R]);print(k,a.mean(0)[2:].round(6))
 if k=='score':print(a.std(0)[2:,2].round(5))
print([(r['seed'],r['gates']) for r in R if not r['passes']])
from pm7.integrated.r435.network import Reliability
r=Reliability()
rng=np.random.default_rng(435)
xx=np.ones((3,8));yy=xx.copy();xy=xx*0
for _ in range(40):
    a=rng.normal(size=(3,8,8));b=rng.normal(size=(8,8))*np.arange(8);truth=rng.normal(size=b.shape)
    _,g=r.combine(a,b)
    assert np.allclose(g,np.clip((xx-xy)/(xx+yy-2*xy),0,1))
    r.update(a,b,truth)
    for i in range(3):
        for j in range(8):
            u=a[i,:,j]-truth[:,j];v=b[:,j]-truth[:,j]
            xx[i,j]=.95*xx[i,j]+.05*(u@u)/8
            yy[i,j]=.95*yy[i,j]+.05*(v@v)/8
            xy[i,j]=.95*xy[i,j]+.05*(u@v)/8
if (here/'initial/results.json').exists():
    for r,o in zip(R,json.load(open(here/'initial/results.json'))):
        ix=[1,2,5,6,8]
        assert np.array_equal(np.array(r['log'])[:,2:29].reshape(-1,9)[:,ix],np.array(o['log'])[:,2:29].reshape(-1,9)[:,ix])
