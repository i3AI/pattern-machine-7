from run import *
rows=json.loads((here/'results.json').read_text())
def check(pair):
 k,n=pair;r=rows[k];off=0 if n==36 else 2
 x,g,s,c,state,m,p=source(k,n)
 d=dict(np.load(here/f'raw{k}_{n}.npz'));actual=d['x']
 goals=np.random.default_rng([889,k,n]).normal(size=(len(c),n))
 assert np.array_equal(d['cmd'],c*d['choices'][:,0,None])
 other=x-.30*np.repeat(state[:,g]*s,8,axis=0)
 assert np.allclose(actual,np.where(d['choices'][:,0,None].repeat(8,0)>0,x,other))
 base=live(actual,m,[883,k,n])['pred'][:,0,0]
 assert np.allclose(base,d['base'])
 q=infer(actual,m,base,g,s,d['cmd'])
 z=slow(actual,m,base[::8],d['cmd'],q)
 assert np.allclose(d['future'],z['future']) and np.allclose(d['pred'],q['pred'])
 if k==0:
    corrupted=x.copy();corrupted[~m]=30;corrupted[8192:]=80
    test=play(corrupted,m,k,g,s,c,state,goals)
    assert np.allclose(test['shifts'][:1025],d['shifts'][:1025])
    reverse=goals.copy();reverse[768]*=-1
    assert play(x,m,k,g,s,c,state,reverse)['choices'][768,0]==-d['choices'][768,0]
 sign=d['choices'][:,0,None]
 for j,col in enumerate([0,1,3,4]):
    assert np.allclose(z['future'][768:,col],(base[6144::8]+d['shifts'][768:,j]*sign[768:]).clip(0,1))
 assert np.allclose(d['shifts'][768:,5],.15*z['action'][768:]*sign[768:])
 assert np.array_equal(d['choices'][768:],np.where((d['shifts'][768:]*goals[768:,None]).sum(2)<0,-1,1))
 def util(y):return (y.reshape(-1,8,n).mean(1)*goals).sum(1)/np.abs(goals).sum(1)
 a,b=util(x),util(other)
 err=np.maximum(a,b)[:,None]-np.where(d['choices']>0,a[:,None],b[:,None])
 assert np.allclose(d['loss'],err)
 for j,(lo,hi) in enumerate(periods):
    assert np.allclose(r['cost'][off+j],err[lo:hi].mean(0))
    for ex in r['data'][off+j]:
        t=ex['i']
        assert np.isclose(ex['value'],(a[t]-b[t])/2) and np.allclose(ex['loss'],err[t]) and np.allclose(ex['truth'],(x[8*t]-other[8*t])/2)
    yy=actual.reshape(-1,8,n)[lo:hi]
    early=(q['pred'][lo:hi,:,1]-yy[:,1:].mean(1)[:,None])**2
    late=(z['future'][lo:hi]-yy.mean(1)[:,None])**2
    sc=~m[lo*8:hi*8:8]
    fast=np.mean([early.transpose(0,2,1)[sc&((p[1]//12)%3==l)].mean(0) for l in range(3)],0)
    assert np.allclose(r['rates'][off+j],np.r_[fast,late.mean((0,2))])
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:list(pool.map(check,[(k,n) for k in range(12) for n in (36,72)]))
 a=np.array(json.loads((here/'estimates.json').read_text()))
 v=np.array([r['cost'] for r in rows])
 idx=np.random.default_rng([889,1]).integers(0,12,(50000,12))
 d=v-v[:,:,:1]
 assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
 for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
 assert np.allclose(v,np.load(here/'scores.npy'))
 r=np.array([x['rates'] for x in rows])
 for i in range(4):
  print(i,v[:,i].mean(0).round(6),a[i,1:,1].round(6),[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,7)])
  print(np.quantile((r[:,i,[3,10]]-r[:,i,[0,5]])[idx].mean(1),[.025,.975],0))
