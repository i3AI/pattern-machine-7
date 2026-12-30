from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    P,R,E,M=[np.load(here/f'{name}{k}.npy') for name in ['out','route','loss','mu']]
    seq=episodes(k);next(seq)
    truth=[];layouts=[]
    for h,(layout,job) in enumerate(seq):
        assert layout.sum()==2;layouts.append(tuple(layout))
        score=np.zeros((6,4,2));avg=np.zeros((4,2))
        for j,(X,Y,s,x,y,t,q,T) in enumerate(zip(*job)):
            i=h*128+j;truth.append(T)
            assert t!=s
            score[:,s]+=E[i]
            assert np.array_equal(R[i],[np.argmin(score[0,t]),np.argmin(score[1].sum(0)),np.argmin(avg[t]),2,layout[t],0])
            avg[s]+=((M[:,s,None]-y)**2).mean((1,2))
    assert len(set(layouts))==6 and len(truth)==768
    T=np.stack(truth)
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=np.square(P-T[:,None]).mean((2,3))
    late=np.arange(len(P))%128>=32
    for j,m in enumerate([late,~late,late&(R[:,4]==0),late&(R[:,4]==1)]):
        z=np.flatnonzero(m);assert np.allclose(r['acc'][j],(R[z]==R[z,4,None]).mean(0))
        for i,H in enumerate([reg,err]):
            assert np.allclose(r['cost'][j*2+i],H[m].mean(0))
            for ex,l in zip(r['data'][j*2+i],[z[0],z[H[z,0].argmax()]]):
                assert ex['i']==l and np.array_equal(ex['truth'],T[l]) and np.array_equal(ex['pred'],P[l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([818,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[:2,1:,1:3].round(5));print(np.array([r['acc'] for r in rows]).mean(0))
for i in range(2):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
