from run import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def switches():
    u=Unit(np.zeros((8,8)));v=Unit(np.ones((8,8)))
    fields={'gram':1,'cross':1,'tables':2,'log':2,'keys':2,'prev':2,'risk':4,'T':4,'C':4,'G':4,'h':4}
    assert set(vars(u))==set(fields)
    for key in fields:
        if key=='tables':v.tables[0][0]=1
        else:getattr(v,key).fill(1);getattr(u,key).fill(0)
    for i in range(8):
        obj=u.fork(v,i)
        for key,bit in fields.items():
            a=getattr(obj,key);expected=getattr(v if i&bit else u,key)
            assert a is not expected
            if key=='tables':assert a==expected and a[0] is not expected[0]
            else:eq(a,expected)
def audit():
    switches()
    raw=np.load(here/'scores.npy');assert raw.shape==(12,2688,8,6)
    original=np.load(here.parent/'620'/'scores.npy').reshape(12,-1,5)
    eq(raw[:,:,0,:5],original[:,-2688:]);eq(raw[:,:,7,:5],original[:,2688:5376])
    # Communication cannot influence the private model stream in this version.
    eq(raw[:,:,:4,3],raw[:,:,4:,3]);eq(raw[:,:,:4,5],raw[:,:,4:,5])
    rows=json.loads((here/'results.json').read_text());assert len(rows)==12
    for k,(r,L) in enumerate(zip(rows,raw)):
        z,p,m,g=data(k,True);y,q,n,h=data(k,False)
        eq(z[19072:],y[2688:]);eq(p,q);eq(m[19072:],n[2688:])
        for a,b in zip(g,h):eq(a-16384,b)
        cost=np.stack([L[a-2688].mean(0) for a in h])
        eq(r['cost'],cost);eq(r['win'],cost[:,:,0]<cost[:,0:1,0])
        for ids,first,worst in zip(h,r['samples'][::2],r['samples'][1::2]):
            j=ids-2688
            assert first['t']==ids[0]+16384 and worst['t']==ids[np.argmax(L[j,0,0]-L[j,7,0])]+16384
            for a in (first,worst):
                t=a['t'];v=m[t,:4];assert a['j'] in m[t,4:]
                eq(a['prev'],z[t]);eq(a['v'],v);eq(a['seen'],z[t+1,v]);eq(a['target'],z[t+1,a['j']])
                pred=np.array(a['pred']);O=np.array(a['opts']);B=np.array(a['prob']);w=np.array(a['weights'])
                eq(B.sum(1),1);eq(pred[:,3],(B[:,:,None]*O).sum(1))
                eq(pred[:,0],pred[:,3]+((pred[:,1:3]-pred[:,3:4])*w[:,:,None]).sum(1))
                eq(pred[:,4],pred[:,1:3].mean(1));eq(O[:4],O[4:]);eq(B[:4],B[4:])
                assert w.min()>=-1e-12 and w.sum(1).max()<=1+1e-12
        first=r['samples'][10];O=np.array(first['opts']);B=np.array(first['prob'])
        eq(O[0,:7],O[2,:7]);eq(O[1,:7],O[3,:7]);eq(B[0],B[1]);eq(B[2],B[3])
    print('621 endpoints, interventions, private invariance, scores and examples verified')
if __name__=='__main__':audit()
