from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');fit_errors=[]
def check(k,w):
    train,E,pos,order,sh=scene(k,w)
    states=np.load(here/f'state{k}_{w}.npy')
    for b,st in enumerate(states):
        z=st[:,5:]
        assert np.allclose(z.T@z,np.eye(2))
        coord=np.column_stack([z,np.ones(len(z))])
        fit_errors.append(np.max(abs(coord@np.linalg.lstsq(coord,pos,rcond=None)[0]-pos)))
        for action in range(5):
            U=np.concatenate([np.column_stack([x[a==action],y[a==action]]) for a,x,y in train[:b+1]])
            rho=np.corrcoef(U.T)[:w*w,w*w:]
            assert np.array_equal(st[:,action],np.where(rho.max(0)>.65,rho.argmax(0),-1))
    for j,pred in enumerate(np.load(here/f'raw{k}_{w}.npy')):
        l=(w==12)*8+j;x,p,q,y,src,stay=E[j%4]
        assert (p[:,:,0]==p[:,:,1]).all()
        assert (pred>=0).all() and (pred<=1).all()
        M=np.tile(np.eye(2,dtype=int),(128,4,1,1));b=np.zeros((128,4,2),int);hist=[]
        for key in np.moveaxis(order[p],2,0):
            b+= (M@np.array([[1,0],[-1,0],[0,1],[0,-1],[0,w-1]])[key][...,None])[...,0]
            M=M@np.where((key==4)[...,None,None],np.array([[0,1],[-1,0]]),np.eye(2,dtype=int))
            hist.append((M.copy(),b.copy()))
        end=pos@M.swapaxes(-1,-2)+b[:,:,None]
        grid=np.full((28,28),-1);off=(28-w)//2;grid[tuple((pos+off).T)]=np.arange(w*w)
        assert np.array_equal(src,grid[end[...,0]+off,end[...,1]+off])
        visible=src>=0
        for mat,origin in hist:
            local=(end-origin[:,:,None])@mat
            visible&=((local>=0)&(local<w)).all(-1)
        assert np.array_equal(visible,stay)
        sheet=sheets(k)[j%2].reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28)
        assert np.array_equal(y,sheet[np.arange(128)[:,None,None]+128*(1-j%2),end[...,0]+off,end[...,1]+off])
        for z,mask in enumerate([None,(src>=0)&~stay]):
            if z==0:
                payoff=np.take_along_axis(y,q[:,None,None],2)[:,:,0]
                pick=np.take_along_axis(pred,q[:,None,None,None],3)[:,:,:,0].argmax(2)
                score=payoff.max(1)[:,None]-np.take_along_axis(payoff,pick,1)
                assert np.allclose(score.mean(0),s[k,l*2])
            else:
                e=(pred-y[:,None])**2
                assert np.allclose(e.transpose(1,0,2,3)[:,mask].mean(1),s[k,l*2+z])
                score=(e*mask[:,None]).sum((2,3))/np.maximum(1,mask.sum((1,2)))[:,None]
            for b,obs in enumerate(r['data'][l*2+z]):
                i=obs['t'];h=obs['q']
                if b:assert i==score[:,0].argmax()
                assert np.array_equal(x[i],obs['x']) and np.array_equal(pred[i,:,:,h],obs['pred']) and np.array_equal(y[i,:,h],obs['true'])
                if z:assert np.array_equal(mask[i,:,h],obs['ok'])

for k,r in enumerate(rows):
    for w in [6,12]:check(k,w)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([795,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print('coordinate reconstruction',np.max(fit_errors))
for i in range(0,32,2):
    print(i,v.mean(0)[i].round(4),v.mean(0)[i+1].round(4),a[i,1,1:3].round(5),a[i+1,1:5,1].round(5),np.flatnonzero(d[:,i,1]<=0))
    if i%4==0 and i%16<8:print('ink change',np.quantile((v[:,i+8,0]-v[:,i,0])[idx].mean(1),[.025,.975]))

