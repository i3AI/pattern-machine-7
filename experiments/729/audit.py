from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
prior=here.parent/'728'/'scores.npy'
assert np.array_equal(np.load(prior)[:,:,:,[0,2,4]],scores[:,:,:,[3,4,5]])
success=[]
for k,row in enumerate(rows):
    r,u,m,w,h,v,ids,x,g=world(k)
    assert np.array_equal(row['visits'],v)
    used=np.array(row['used']);ass=np.array(row['assigned'])
    assert (used[:8]==-1).all() and np.array_equal(used[8:],ass[:-8])
    assert np.array_equal(ass,ass[::8].repeat(8,0))
    assert np.all(ass[:,4]==0)
    maj=[np.bincount(ass[v==j,0]).argmax() for j in range(6)]
    success.append(len(set(maj[:3]))==3 and maj[3:]==[maj[1],maj[0],maj[2]] and all((ass[v==i,0]==maj[i]).mean()>.5 for i in range(6)))
    print(k, list(map(int,maj)),success[-1])
    for j,mask in enumerate(masks(v)):
        assert np.allclose(scores[k,:,:len(v)][:,mask].mean(1),row['cost'][2*j:2*j+2])
        for e in row['data'][j]:
            t=e['t'];p=np.array(e['p'])
            y=feat(x[t],u[ids[t]])@m
            assert np.allclose(e['y'],y) and np.allclose(e['x'],x[t]) and mask[t]
            pick=(p@g[t]).argmax(1)
            assert np.array_equal(pick,e['pick']) and np.allclose(scores[k,0,t],(y@g[t]).max()-(y@g[t])[pick])
            assert np.allclose(scores[k,1,t],((p-y)**2).mean((1,2)))
    for kind in (0,2):
        r,*_=world(k);tr=[];age=[];streak=0
        for t in range(0,len(v),8):
            raw,y=draw(r,u,m,ids[t:t+8])
            z=y.mean(2).reshape(128,6)*4;z-=z.mean(0)
            i,j=np.triu_indices(12)
            f=(raw[:,:,:,i]*raw[:,:,:,j]).mean(2).reshape(128,-1)*4
            f[:,i==j]/=np.sqrt(2);f-=f.mean(0)
            if tr:
                ss=[]
                for mat in tr:
                    p=f@mat;p-=p.mean(0)
                    sigma=np.sqrt(np.trace((z.T@z)@(p.T@p))/127)
                    ss.append(np.sum(z*p)/sigma)
                a=int(np.argmax(ss));streak=streak+1 if max(ss)<2 else 0
                if streak>=2 and age[-1]>=96 and len(tr)<3:a=len(tr);streak=0
            else:a=0
            if a==len(tr):tr.append(np.zeros((78,6)));age.append(0)
            assert a==ass[t,kind]
            tr[a]+=f.T@(z if kind==0 else np.roll(z,1,0));age[a]+=8
print('reused',sum(success))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([729,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[14,:,1:3].round(5))
print([np.flatnonzero(d[:,14,j]<=0).tolist() for j in range(1,7)])
