from pathlib import Path
import runpy,json,numpy as np
here=Path(__file__).resolve().parent
source=runpy.run_path(str(here/'run.py'))
unit=source['Span']
read=unit.read
examples=json.loads((here/'results.json').read_text())
def verify(bank,ids,x):
    out,best=read(bank,ids,x)
    for i in (0,1035,4084):
        dist=np.sum((bank[:,ids]-x[i])**2,(1,2))
        assert best[i]==dist.argmin()
        assert np.allclose(out[i],np.average(bank,axis=0,weights=np.exp(-(dist-dist.min())/.25)))
    return out,best
unit.read=staticmethod(verify)
for r in examples:
    repeat=source['run'](r['seed'])
    for a,b in zip(r['examples'],repeat['examples']):
        assert np.allclose(a['pred'],b['pred'])
        p=np.array(a['pred'])[:,:2]
        y=np.array(a['actual'])[:2]
        assert np.allclose(a['normal'],np.sum((p-y)**2,(1,2)))
        assert np.allclose(a['swapped'],np.sum((p-y[::-1])**2,(1,2)))
print('Masked distances, normalized readouts, saved examples and paired scores verified.')
