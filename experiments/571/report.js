const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Shared causes','Separate causes']);options('size',['48 familiar','192 familiar']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const names=['Feedback','No feedback','Wrong','Upper','Direct','Relay','Ideal']
options('method',names);options('sample',['First independent choice','Middle','Last'])
options('metric',['Early reading','First pulse','Second pulse','Joint control','First control','Second control','Final half joint']);$('metric').value='3'
options('reference',['Feedback','No feedback','Upper','Direct','Relay','Ideal'])
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],p=n('metric'),j=n('method'),e=r.paths[j].samples[n('sample')]
$('signals').innerHTML='<p>'+r.taught+' of '+r.n/2+' new controls had a teaching signal. Tick '+e.t+', signed choice '+e.action+', pending '+e.pending.join(', ')+'. Early estimates refer to the positive direction. Each plot has its own scale.</p>'+signals([['State',e.state],['Goal',e.goal],['Before correction',e.prior],['Stored early estimate',e.code],['Correct early signal',e.early],...(e.count?[['First teaching mean over '+e.count+' pulses for this button',e.teacher]]:[]),['Predicted signed pulse',e.pulse],['True pulse',e.actual],['Forecast levels',e.out],['True levels',e.truth]])+table(['Method','Chosen press','Predicted levels','Actual levels'],r.paths.map((a,h)=>{let b=a.samples[n('sample')];return [names[h],b.action,V(b.out),V(b.truth)]}))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['family','size','seed','sample','method','metric','reference'])$(id).onchange=show
show()
