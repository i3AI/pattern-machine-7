from run import *
from pm7.integrated.r511.unit import unit
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-7)
def validate(a,b,h,p):
    t,x=a;s,y=b
    j=np.searchsorted(t,s-h,side='right')-1
    valid=j>=0
    X=np.column_stack([np.ones(len(t)),x])
    for u in [0,len(t)//4,len(t)//2,len(t)-1]:
        z=valid&(s<=t[u])
        A=np.vstack([X[j[z]],np.eye(9)])
        B=np.vstack([y[z],np.zeros((9,8))])
        check(X[u]@np.linalg.lstsq(A,B,rcond=None)[0],p[1][u])
    if len(t)==1536:
        v=len(t)//2
        q=y.copy();q[s>t[v]]*=3
        check(unit(a,(s,q),h)[1][:v+1],p[1][:v+1])
    return p
rows=json.loads((here/'results.json').read_text())
data=[world(k) for k in range(24)]
nets=[layers(x) for x,y in data]
for k,(r,(x,y)) in enumerate(zip(rows,data)):
    net=nets[k];other=nets[(k+1)%24]
    src,lo,mid,hi,end=net
    for j in range(4):
        for arr,n in [(src[j],3072),(mid[j],1536),(end[j],768)]:assert len(arr[0])==n and (np.diff(arr[0])>0).all()
        check(x[j][src[j][0]],src[j][1])
        for a,b in [(lo[j],mid[j]),(hi[j],end[j])]:
            ix=np.searchsorted(a[0],b[0]);check(a[0][ix],b[0]);check(a[1][ix],b[1])
        validate(src[j],src[j^1],2,lo[j]);validate(mid[j],mid[j^2],8,hi[j])
    check(end[0][0],r['sent'])
    msg,extra=paths(net,other)
    self1,self2,broken1,broken2,d1,d2=extra
    def thin(a):return mid[0][0],a[1][np.searchsorted(a[0],mid[0][0])]
    triplets=[(src[0],src[1],2,lo[0]),(mid[0],mid[2],8,hi[0]),(src[0],src[0],2,self1),(thin(self1),thin(self1),8,self2),(src[0],other[0][1],2,broken1),(thin(broken1),other[2][2],8,broken2),(src[0],src[2],8,d1),(src[0],src[3],8,d2)]
    for a in triplets[2:]:validate(*a)
    t=end[0][0]
    for j,a in enumerate([hi[0],src[0],lo[0],self2,broken2,(d1[0],(d1[1]+d2[1])/2),d1]):
        sent=a[1][np.searchsorted(a[0],t)]
        check(np.repeat(np.vstack([np.zeros(8),sent]),np.diff(np.r_[0,t,N]),0),msg[:,j])
    check(msg[:,7],0)
    for j,start in enumerate([4096,8192,11264]):
        fit=np.arange(start,start+256)
        p=[]
        for a in msg.transpose(1,0,2):
            X=np.column_stack([np.ones(N),a])
            p.append(X@np.linalg.lstsq(np.vstack([X[fit],np.eye(9)]),np.vstack([y[fit],np.zeros((9,2))]),rcond=None)[0])
        p=np.stack(p,1);loss=((p-y[:,None])**2).mean(2)
        if j:
            a,b=windows[j+2];check(loss[a:b].mean(0),r['fresh'][j-1]);continue
        for c,(a,b) in zip(r['cost'],windows):check(c,loss[a:b].mean(0))
        for e in r['samples']:
            i=e['t'];check(e['msg'],msg[i]);check(e['out'],p[i]);check(e['target'],y[i]);check(e['err'],loss[i])
            for s,(a,b,h,out) in zip(e['examples'],triplets):
                v=np.searchsorted(a[0],s['target_t']-h,side='right')-1
                assert a[0][v]==s['t']
                check(s['x'],a[1][v]);check(s['out'],out[1][v]);check(s['y'],b[1][np.searchsorted(b[0],s['target_t'])])
idx=np.random.default_rng([511,2]).integers(0,24,(50000,24))
def stat(d):return [d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()]
c=np.array([r['cost'] for r in rows]);fresh=np.array([r['fresh'] for r in rows])
z=json.loads((here/'estimates.json').read_text())
for j,a in enumerate([*c.transpose(1,0,2),(c[:,0]+c[:,2])/2]):
    check(a.mean(0),z['cost'][j])
    for h in range(8):check(stat(100*(a[:,h]-a[:,0])/a[:,h]),z['effects'][j][h])
for j in range(2):check(stat(100*(c[:,j+3,0]-fresh[:,j,0])/fresh[:,j,0]),z['excess'][j])
print('timestamps, direct local fits, hidden suffixes, all reader outcomes, examples and seed intervals verified')
