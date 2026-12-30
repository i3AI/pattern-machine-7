from run import *
from pm7.integrated.r748.unit import posterior
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    seq,age,y,v,*rest=np.load(here/f'trace{k}.npy').T
    p=np.stack(rest[:7],1);weights=np.stack(rest[7:],1)
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'751'/f'practice{k}.npy'))
    assert np.array_equal(r['starts'],np.flatnonzero(age==0))
    cuts=r['cuts'];assert cuts[:5]==[cuts[0]]*5 and np.array_equal(cuts[5],np.arange(16,len(y)//8,16))
    assert np.array_equal(cuts[6],(np.array(r['starts'][1:])+7)//8)
    err=(p-y[:,None])**2;reg=np.abs(y[:,None])*((p>0)!=(y[:,None]>0))
    for i,t in enumerate(slices(seq,age)):
        if i<2:assert t.sum()==24*24
        assert np.allclose(s[k,2*i:2*i+2],[reg[t].mean(0),err[t].mean(0)])
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.array_equal(o['pred'],p[j]) and o['true']==y[j]
        assert np.isclose(reg[j,0],reg[t,0].max())
    if k<2:
        F,C,x,z,yy,vv,vis,ages,log=stream(k)
        assert np.allclose(y,yy) and np.allclose(v,vv) and np.array_equal(seq,vis)
        fast=Unit(F,C,'Infer');pair=Pair(F,C,'Infer',['Repeat'],k,frame(C));h=pair.top[0]
        examples=[];last=None
        for t in range(len(y)//8):
            j=8*t;X=z[j:j+8];Y=v[j:j+8]
            a,b,w=fast.issue(X,t)
            assert np.allclose(a,p[j:j+8,1])
            c,q=pair.issue(X,t,False);assert np.allclose(q[0][0],p[j:j+8,0])
            fast.learn(X,Y,t);pair.learn(X,Y,t)
            if t in cuts[0]:
                curr=h.R@fast.memory[-1]
                if last is not None:
                    if t in h.cuts:examples=[]
                    examples.append((last,curr))
                    H,J=[np.stack(s) for s in zip(*examples)]
                    W=np.linalg.solve(H.T@H+.5*np.eye(72),H.T@J)
                    assert np.allclose(W,h.W)
                    initial=h.inv@(curr@W)
                else:initial=np.zeros(72)
                last=curr
                coeff,ev=posterior(F,X,Y-X@initial)
                assert np.allclose(h.hyp.b,initial+coeff) and np.isclose(h.hyp.log,ev)
        assert fast.cuts==cuts[0] and h.cuts==r['upper'][0]
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([752,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[2,:,1:4].round(6),a[4,1,1:3])
print('upper',[[len(z) for z in r['upper']] for r in rows])
for j in range(1,7):print(j,np.flatnonzero(d[:,2,j]<=0))
for j in [1,4]:
 x=d[:,2,j]-d[:,2,3];print('static savings',j,x.mean(),np.quantile(x[idx].mean(1),[.025,.975]))

