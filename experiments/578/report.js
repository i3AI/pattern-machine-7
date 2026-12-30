const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Same causes','Different causes']);options('size',['16 inputs','64 inputs']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const names=['State','Scalar','Full','Random','Known','True','Zero']
options('method',names.slice(0,6));options('sample',['First test','Largest State error'])
options('visit',['A return','B return']);$('visit').value='1'
options('metric',['Prediction error','Choice regret'])
options('reference',['State','Scalar','Full','Known','True'])
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],z=n('visit'),p=2*z+n('metric'),e=r.samples[2*z+n('sample')],j=n('method')
$('signals').innerHTML='<p>Tick '+e.t+'. The original reader predicted '+F(e.prior)+' for the earlier question, with true effect '+F(e.oldTarget)+'. The new effect is '+F(e.target)+'. Bars use separate scales.</p>'+signals([['Sensor',e.sensor],['Next reading forecast',e.early],['Next noisy reading',e.read],['Clean reading',e.actual],[names[j]+' current input',e.current[j]],['Longer trace',e.past[j]]])+table(['Method','New forecast','Chosen sign','Regret'],names.map((name,k)=>[name,F(e.pred[k]),e.pred[k]>=0?'+':'−',F(Math.abs(e.target)-(e.pred[k]>=0?1:-1)*e.target)]))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['size','family','seed','visit','method','metric','sample','reference'])$(id).onchange=show
show()
