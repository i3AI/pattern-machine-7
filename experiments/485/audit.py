from run import *
rows=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'483/results.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
assert len(rows)==len(old)==20
for r,o in zip(rows,old):
    assert r['seed']==o['seed']
    for key in ['tail','start','life']:check(np.array(r[key])[...,3:],np.array(o[key])[...,[0,1,4,5]])
    for e in r['examples']:
        if e['i']%512==0:
            original=next(q for q in o['examples'] if q['i']==e['i'])
            check(np.array(e['pred'])[:,:,3:],np.array(original['pred'])[:,:,[0,1,4,5]])
    v,t,b,l=[np.array(r[z]) for z in ['visits','tail','start','life']]
    check(l,v.reshape(2,2,2,2,7).mean(1))
    for j,name in enumerate(['live','late']):
        g=1-l[...,j]/l[...,6]
        z=l[0,:,1]
        gates=[*(g[0].ravel()>=.05),*(g[0,:,0]>=.03+g[1,:,0]),*(t[0,:,:,j]<=1.05*t[0,:,:,3]+.005).ravel(),*(b[0,:,:,j]<=1.15*b[0,:,:,3]+.01).ravel(),any(y[j]<=.98*min(y[2:4]) for y in z),all(y[j]<=1.02*min(y[2:4])+.005 for y in z)]
        check(gates,r['gates'][j]);assert r[name]==all(gates)
    assert r['history']==(any(y[0]<=.98*y[1] for y in z) and all(y[0]<=1.02*y[1]+.005 for y in z))
# Independent single-seed reconstruction using emitted corrected states and direct slot lists.
s,mask,slots=data([43200]);x=np.where(mask,s,np.nan)
change=x[:,:520].copy();change[:,519]*=-1
prefix=list(stream(change,slots));hist=np.zeros((8194,3,8));idx=[];loss=[]
mom=np.tile(np.array([1.,1.,0.])[:,None,None],(1,3,8))
for i,(p,tr) in enumerate(stream(x,slots)):
    if i<519:check(p,prefix[i][0])
    if i==519:check(p[:,0],prefix[i][0][:,0])
    if i%512 in (0,127):
        e=next(e for e in rows[0]['examples'] if e['i']==i)
        check(e['trace'],tr);check(e['pred'],p);check(e['current'],s[:,i]);check(e['visible'],mask[0,i])
    f,slow,u,base,mem,w=tr[0].transpose(1,0,2)
    check(base,f+(slow-f)*u);check(p[0,0,:3],base+(mem-base)*w)
    a,b,c=mom;check(w,np.clip((a-c)/np.maximum(a+b-2*c,1e-12),0,1))
    v=x[0,i];g=v-base;h=v-mem
    mom=np.where(np.isfinite(v),.98*mom+.02*np.stack([g*g,h*h,g*h]),mom)
    if i>=4:
        slot=slots[0,i-4]
        if len(idx)<512:assert slot==len(idx);idx.append(i-4)
        elif slot<len(idx):idx[slot]=i-4
        if i%37==0 or i in (4,515,516,2048,4096,6144):
            for j in range(3):
                d=np.sum((hist[idx,j]-hist[i,j])**2+(hist[np.array(idx)+1,j]-hist[i+1,j])**2,axis=1)
                order=sorted(range(len(d)),key=d.__getitem__)[:12]
                labels=x[0,[idx[(k+(len(idx)//2 if j==2 else 0))%len(idx)] for k in order]]
                for ch in range(8):
                    good=np.isfinite(labels[:,ch])
                    if not good.any():check(mem[j,ch],base[j,ch]);continue
                    distance=d[order][good]
                    check(mem[j,ch],np.average(labels[good,ch],weights=np.exp((distance.min()-distance)/2)))
    hist[i+2]=p[0,1,[0,3,2]]
    loss.append(np.stack([np.mean((r[...,~m]-y[~m])**2,-1) for r,m,y in zip(p,mask[:,i],s[:,i])]))
loss=np.stack(loss,1)
for key,starts,width in [('visits',range(0,8192,2048),2048),('tail',range(1024,8192,2048),1024),('start',[4096,6144],128)]:
    check(rows[0][key],np.stack([loss[:,i:i+width].mean(1) for i in starts],1))
print('verified 483 controls, delayed masked memory, weights, switches, all gates')
