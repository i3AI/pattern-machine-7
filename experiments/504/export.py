from run import *
rows=json.loads((here/'results.json').read_text())
all_data=[]
for k,r in enumerate(rows):
    x,times,edges=world(k)
    m=Replace(x);start=512
    saved={}
    for b in r['probes']:
        t=b['t'];m.update(x[start:t+1]);start=t+128
        np.testing.assert_allclose(m.W.reshape(8,64).T@np.array(b['msg'][0])/8,np.array(b['msg'][4])/4)
        # The next measurement at gap start is hidden. Show the test at reappearance instead.
        saved[t]=dict(inputs=x[start].tolist(),outputs=(x[start]@m.W).tolist(),actual=x[start+1].tolist())
    all_data.append(saved)
(here/'fast.json').write_text(json.dumps(all_data))
