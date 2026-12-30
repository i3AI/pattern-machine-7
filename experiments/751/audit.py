from run import *
from pm7.integrated.r748.unit import posterior
from pm7.integrated.r749.unit import kernel
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    seq,age,y,v,*rest=np.load(here/f'trace{k}.npy').T
    p=np.stack(rest[:6],1);weights=np.stack(rest[6:],1)
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'746'/f'practice{k}.npy'))
    assert np.array_equal(r['starts'],np.flatnonzero(age==0))
    cuts=r['cuts'];assert cuts[0]==cuts[1] and cuts[4]==[]
    assert np.array_equal(cuts[2],np.arange(16,len(y)//8,16))
    assert np.array_equal(cuts[5],(np.array(r['starts'][1:])+7)//8)
    err=(p-y[:,None])**2;reg=np.abs(y[:,None])*((p>0)!=(y[:,None]>0))
    for i,t in enumerate([seq>=16,(seq>=16)&(seq%2==0)&(age>=16)&(age<48),(seq>=16)&(seq%2==1)&(age>=16)&(age<48),(seq>=16)&(seq%2==0)&(age<16)]):
        assert np.allclose(s[k,2*i:2*i+2],[reg[t].mean(0),err[t].mean(0)])
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.array_equal(o['pred'],p[j]) and o['true']==y[j]
        assert np.isclose(reg[j,0],reg[t,0].max())
    if k<2:
        F,C,x,z,yy,vv,vis,ages,log=stream(k)
        assert np.allclose(y,yy) and np.allclose(v,vv) and np.array_equal(seq,vis)
        for l in [0,3]:
            unit=Unit(F,C,names[l]);past=[]
            for t in range(len(y)//8):
                j=8*t;X=z[j:j+8];Y=v[j:j+8]
                a,b,w=unit.issue(X,t)
                assert np.allclose(a,p[j:j+8,l])
                if l==0:assert np.allclose(b,p[j:j+8,1])
                if t%53==0 and j:
                    h=z[unit.start*8:j];q=v[unit.start*8:j]
                    bb,ev=posterior(F,h,q)
                    assert np.allclose(bb,unit.live.b) and np.isclose(ev,unit.live.log)
                    if past:
                        bb,ev=posterior(kernel(np.stack(past[-48:]),C),h,q)
                        assert np.allclose(bb,unit.other.b) and np.isclose(ev,unit.other.log)
                def loglike(K,b):
                    A=.5*np.eye(8)+X@K@X.T;e=Y-X@b
                    return -.5*(e@np.linalg.inv(A)@e+np.log(np.linalg.det(A)))
                cut=bool(t and (loglike(F,np.zeros(72))-loglike(unit.live.P,unit.live.b)>np.log(16) if l==0 else ((b-Y)**2).mean()>1.5))
                assert cut==(t in cuts[l])
                if cut:past.append(unit.live.b.copy())
                unit.learn(X,Y,t)
                if cut:assert np.allclose(unit.memory,past[-48:])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([751,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5))
print(a[::2,:,1:4].round(5))
print(np.array([[len(c) for c in r['cuts']] for r in rows]))
for i,j in [(0,2),(0,3),(0,4),(2,1),(4,1)]:print(i,j,np.flatnonzero(d[:,i,j]<=0))

