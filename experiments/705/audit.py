from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
def check(t,h,g):
    w=np.linalg.solve(t[:9,:9]+np.eye(9),t[:9,9:])
    c=t[9:,9:]-w.T@t[:9,9:]
    z=np.c_[np.ones(len(h)),h]@w
    base=np.einsum('bi,bgi->bg',z[:,16:]-h,g)
    def coef(i,j):
        return np.linalg.inv(c[i:i+8,i:i+8]+np.eye(8))@c[i:i+8,j:j+8]
    chain=coef(0,8)@coef(8,16)
    u=g@chain.T
    var=np.maximum(c.diagonal()[:8],1e-8)
    cov=g@(c[:8,:8]@chain).T
    direct=g@c[:8,16:].T
    return base,z[:,:8],u,var,cov,direct,g@coef(0,16).T
for k,row in enumerate(rows):
    y=streams(k)
    mem=np.zeros((2,33,33))
    assert np.allclose(row['early'],s[k,:,:16].mean(1).reshape(4,9))
    for v in range(2):
        for i in (k%2,1-k%2):
            r=np.random.default_rng([705,k,i,v])
            for t,b in enumerate(y[i][0].reshape(2,128,136,8)[v]):
                h,x,m,z=[b[j:j+128] for j in range(4)]
                u=np.c_[np.ones(128),h,x,m,z]
                if v:
                    g=r.normal(size=(128,2,8));g/=np.linalg.norm(g,axis=2,keepdims=True)
                    base,p,l,var,c,d,f=check(mem.sum(0),h,g)
                    sb,sp,_,sv,sc,_,_=check(mem[i],h,g)
                    j=(c**2/var).argmax(2)
                    idx=[j,j[:,::-1],r.integers(0,8,j.shape),abs(l).argmax(2),np.full_like(j,var.argmax()),-np.ones_like(j),(d**2/var).argmax(2),(sc**2/sv).argmax(2),-2*np.ones_like(j)]
                    pred=[]
                    for q,ii in enumerate(idx):
                        if q==5:pred.append(base)
                        elif q==8:pred.append(base+np.einsum('bgi,bi->bg',f,x-p))
                        else:
                            pred.append((sb if q==7 else base)+np.take_along_axis(((sc/sv if q==7 else (d if q==6 else c)/var)*(x-(sp if q==7 else p))[:,None]),ii[:,:,None],axis=2)[:,:,0])
                    out=np.stack(pred,2)
                    target=np.einsum('bgi,bi->bg',g,z-h)[:,:,None]
                    reg=abs(target)-np.where(out>=0,1,-1)*target
                    assert np.allclose(s[k,i,t],[reg.mean((0,1)),((out-target)**2).mean((0,1))])
                    for ex in row['data'][i]:
                        if ex['t']==t:
                            a0=ex['j']
                            assert np.array_equal(ex['ix'],np.stack(idx,2)[a0])
                            assert np.allclose(ex['p'],out[a0]) and np.allclose(ex['target'],target[a0,:,0])
                mem[i]+=u.T@u
v=s.mean(2).reshape(12,4,9)
assert np.allclose(v,[r['cost'] for r in rows])
idx=np.random.default_rng([705,1]).integers(0,12,(50000,12))
ds=v-v[:,:,:1]
for i in range(4):
    assert np.allclose(a[i,:,1:3],np.percentile(ds[:,i][idx].mean(1),[2.5,97.5],0).T)
    assert np.array_equal(a[i,:,3],(ds[:,i]>0).sum(0))
    print(i,{j:np.where(ds[:,i,j]<=0)[0].tolist() for j in (1,2,3,4,5,6)})
print('mean',v.mean(0).round(6),'lower',a[:,:,1].round(6))
print('separate margin',a[:,7,1]+.05*v[:,:,7].mean(0))
print('Direct savings vs base',np.quantile((v[:,:,5]-v[:,:,6])[idx].mean(1),.025,axis=0))
print('early',s[:,:,:16].mean((0,2)).reshape(4,9).round(6))
print('switch',np.mean([r['switch'] for r in rows]))
