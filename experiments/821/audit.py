from run import *
rows=json.loads((here/'results.json').read_text())
all_data=json.loads((here.parent/'581/digits.txt').read_text())
assert len(np.unique(all_data['indices']))==12*3072
for k,row in enumerate(rows):
    P,Z,C,I,D=[np.load(here/f'{n}{k}.npy') for n in ['out','features','check','index','direct']]
    r=np.random.default_rng([821,k])
    assert np.array_equal(I,r.permutation(np.arange(2656,3072))) and np.array_equal(C[0],C[1])
    im=digits(k)[I];X,Y,U,V,mask=views(im)
    raw=im.reshape(416,196)[:,visible(views)]
    sample=raw[:,r.choice(raw.shape[1],64,replace=False)]
    proj=raw@r.normal(size=(raw.shape[1],64))
    changed=im.copy();changed[:,mask]=37
    for old,new in zip([X,Y,U],views(changed)):assert np.array_equal(old,new)
    labels=np.array(all_data['labels'])[k,I];target=np.eye(10)[labels]
    for j,n in enumerate([32,96]):
        mis=np.concatenate([np.roll(Z[:n],1,0),Z[n:96],np.roll(Z[96:],1,0)])
        for p,F in enumerate([Z,sample,proj,mis,raw,D.reshape(416,64),np.zeros((416,1))]):
            A=F[:n]-F[:n].mean(0);B=F[96:]-F[:n].mean(0)
            u=target[:n].mean(0)
            W=np.linalg.solve(A@A.T+max(.01*np.sum(A*A),1e-10)*np.eye(n),target[:n]-u)
            assert np.allclose(P[j,:,p],u+B@A.T@W)
        for l,H in enumerate([P[j].argmax(2)!=labels[96:,None],((P[j]-target[96:,None])**2).sum(2)]):
            assert np.allclose(H.mean(0),row['cost'][2*j+l])
            for ex in row['data'][2*j+l]:
                i=ex['i'];assert ex['label']==labels[96+i] and np.array_equal(ex['pred'],P[j,i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([821,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print('pixels',raw.shape[1]);print(v.mean(0).round(5));print(a[:,1:,1:3].round(4))
for i in range(4):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,4,5)])
