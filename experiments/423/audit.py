import numpy as np,json
R=json.load(open('results.json'))
for r in R:
 l=np.array(r['log']);s=((l[:,2:].reshape(-1,6,2)-l[:,None,:2])**2).mean(0)
 gates=[np.all(s[4]<=.7*s[5]),np.all(s[0]<=.2*s[5]+.8*s[4]),np.all(s[0]<=.75*s[1]),s[0].sum()<=.8*s[3].sum()]
 assert np.allclose(r['score'],s) and gates==r['gates'] and all(gates)==r['passes'] and (s[0].sum()<=.8*s[2].sum())==r['beats']
 for j in range(2):
  for z in r['links'][j]:
   assert np.allclose((np.array(r['pair'])-z['mean'])@z['weights']+z['bias'],z['pred'])
   assert np.linalg.matrix_rank(z['weights'])==1
  for e in r['examples']:
   assert np.allclose(np.r_[e['target'],np.ravel(e['pred'])],l[e['t']-10240])
   for k,(v,w) in enumerate(zip(e['inputs'][j],r['weights'][j])):
    assert np.isclose(np.dot(v,w),e['pred'][k][j])
    if k<3:
     z=r['links'][j^(k==1)][int(k==2)]
     assert np.isclose(v[1],v[0]*((np.array(e['private'])-z['mean'])@z['direction']))
for key in ['passes','beats','viable']:print(key,sum(r[key] for r in R),[r['seed'] for r in R if not r[key]])
x=np.array([r['score'] for r in R]);print(np.sum([r['gates'] for r in R],0),x.mean(0),x.sum(2).std(0))
