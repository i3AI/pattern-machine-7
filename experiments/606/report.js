const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))


options('pair',['Digits','Waves','Vectors','Digits onset','Waves onset','Vectors onset'])
options('metric',['Four-step error','Decision regret','One-step error or input discrepancy'])
options('sample',['First','Worst relative to Raw'])
options('reference',['Intact','Base','Raw'])
const names=['Intact','Restart','Base','Rotate','Raw','Fallback','Copy']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],e=DATA.rows[n('seed')].samples[2*i+n('sample')]
$('signals').innerHTML='<p>Measured frame '+e.t+', site '+(e.site+1)+'. Correct direction '+(1+e.true.indexOf(Math.max(...e.true)))+'. Each bar plot has its own scale.</p>'+signals([['Previous',e.x[0]],['Current',e.x[1]],['True next',e.near],['True four steps later',e.target]])+table(['Method','Second vector','Four-step forecast','Direction','Regret'],names.map((l,j)=>[l,V(e.signal[j]),V(e.pred[j]),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
