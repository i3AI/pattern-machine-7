from run import *
R=json.loads((here/'results.json').read_text())
assert (here/'code.txt').read_bytes()==b'\n'.join((here.parent/f'{i:03d}'/'run.py').read_bytes() for i in range(1,201))[:N]
for r in R:
 data=source()[N*r['reset']:]
 err,c,_=evaluate(data,set())
 s=[]
 for i in range(0,len(err),8192):
  q=slice(i,i+8192)
  s.append([[np.mean((err[q]-c[q,j,None])**2),np.mean((err[q].mean(1)-c[q,j])**2)] for j in range(7)])
 w=np.array(s).reshape(-1,7,7,2)
 assert np.allclose(w,r['windows'])
 a=w[:,1:].mean(1)
 assert np.allclose(a,r['score'])
 for j in range(7):
  assert r['gates'][j]==all(v[j,0]<=.995*v[6,0] and v[j,1]<=.95*v[5,1] and (window[1:,j,0]<window[1:,6,0]).sum()>=5 for v,window in zip(a,w))
 assert r['timing']==all(v[0,1]<=.97*min(v[2,1],v[3,1]) for v in a)
 for e in r['examples']:
  i=e['t']//8
  assert np.allclose(e['target'],err[i].mean(0)) and np.allclose(e['output'],np.array(e['fast'][0])+c[i]) and np.allclose(e['bits'],np.array(e['fast'])+err[i])
  for j in range(4):
   m=e['links'][j%3]
   assert np.allclose((np.array(e['lag' if j==3 else 'last'])@m['v']-m['m'])@m['w']+m['n'],c[i,j])
  assert np.allclose((np.array(e['history'])-e['mh'])@e['wh']+e['mt'],c[i,4])
 print(r['gates'],r['timing'],r['flags']);print(a.round(6))
 if not r['reset']:
  cut=N+32768;alt=data[:cut+4096].copy();alt[cut:]^=255
  e2,c2,_=evaluate(alt,set())
  assert np.allclose(err[:cut//8],e2[:cut//8]) and np.allclose(c[:cut//8+1],c2[:cut//8+1])
  early=w[-1,0,:,0];late=a[-1,:,0]
 else:print('carry/reset',early/w[0,0,:,0],late/a[0,:,0])
