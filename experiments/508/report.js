const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Forecast','Forward','Direct','Timing','Broken','Local'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('family',['Continuous','Digital']);options('seed',R.slice(0,24).map(r=>r.seed));options('sample',['First send after warmup','Step 12,288','Largest loss']);options('portion',['After warmup','First 2,048'])
function draw(){
 const [f,k,j,p]=['family','seed','sample','portion'].map(id=>+$(id).value)
 const r=R[f*24+k],e=r.samples[j],a=(p?S.early:S.cost)[f]
 const timeline=(name,ids)=>[name,'<svg width="320" height="16" viewBox="0 0 320 16">'+ids.filter(t=>t<=e.t&&t>e.t-320).map(t=>'<rect x="'+(319+t-e.t)+'" width="1.6" height="16" fill="#15796e"/>').join('')+'</svg>']
 $('io').innerHTML=table(['Transmissions','320 steps ending at '+e.t],[timeline('Source to middle',r.first),timeline('Middle to consumer',r.second),timeline('Direct',r.direct)])+'<p>Middle update at '+e.last+' · input '+V(e.held)+'<br>Middle forecast · '+V(e.middle)+'<br>Source answer · '+V(e.mTarget)+'</p><p>Consumer input · '+V(e.local)+'<br>Consumer answer · '+V(e.y)+'</p>'+table(['Method','Remote input','Consumer forecast','Error'],K.map((v,i)=>[v,V(e.remote[i]),V(e.out[i]),e.err[i].toFixed(4)]))
 $('graph').innerHTML=table(['Method','Slow changes','Fast changes'],K.map((v,i)=>[v,...a.map(z=>'<meter min="0" max=".7" value="'+z[i]+'"></meter> '+z[i].toFixed(4))]))
}
for(const id of ['family','seed','sample','portion'])$(id).onchange=draw
draw()
