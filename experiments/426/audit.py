import numpy as np,json
R=json.load(open('results.json'))
for r in R:
 l=np.array(r['log']);err=(l[:,2:].reshape(-1,9,2)-l[:,None,:2])**2
 s=np.stack([a.mean(0) for a in np.split(err,[2048,6144,8192])])
 assert np.allclose(r['score'],s)
 for k in range(9):
  checks=[a[k,0]<=.7*a[7,0] for a in s]+[s[-1,k,0]<=1.5*s[0,k,0]+.03,s[-1,k,1]<=.7*s[-1,7,1],s[0,k,1]>=.85*s[0,7,1]]
  assert checks==r['checks'][k] and all(checks)==r['gates'][k] and r['viable'][k]==all(s[-1,k]<=.7*s[-1,7])
 late=s[-1].sum(1)
 assert r['beats']==(late[0]<=.8*min(late[2],late[5])) and r['basis']==(late[0]<=.9*late[3])
 for e in r['examples']:
  assert np.allclose(l[e['t']-6144],np.r_[e['target'],np.ravel(e['pred'])])
  for i,m in enumerate(e['models']):
   assert np.allclose((np.array(e['raw'])@m['v']-m['m'])@m['w']+m['n'],e['messages'][i])
  for j in range(2):
   for k,(v,w) in enumerate(zip(e['inputs'][j],e['weights'][j])):
    assert np.isclose(np.dot(v,w),e['pred'][k][j])
    if k<7:
     assert np.allclose(v[1:],v[0]*np.array(e['messages'][k][2*j:2*j+2]))
     assert w==r['examples'][0]['weights'][j][0]
for k in ['gates','viable','beats','basis']:print(k,np.sum([r[k] for r in R],0))
x=np.array([r['score'] for r in R]);print(x.mean(0).round(4),x[:,-1].sum(2).std(0).round(4))
for i in [0,3,4]:print(i,[(r['seed'],np.where(~np.array(r['checks'][i]))[0].tolist()) for r in R if not r['gates'][i]])
