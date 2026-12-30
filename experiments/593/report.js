const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('pair',Array.from({length:16},(_,i)=>'Push '+(i+1)))
function listen(){for(let id of ['seed','sample','pair','reference','metric'])$(id).onchange=draw;draw()}
const names=['Teach','Frozen','Late','Linear','True','Ideal']
options('sample',['First probe','Worst Teach choice']);options('metric',['Hidden forecast','Excess loss','Visible forecast','Hidden goal']);$('metric').value='1';options('reference',['Teach','True','Linear'])
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],e=r.samples[n('sample')],p=n('metric'),q=n('pair')
$('signals').innerHTML='<p>Probe '+e.t+'. The following state and pushes are fresh inputs. The learner has no access to their outcomes.</p>'+signals([['Current sites and platform',e.state],['Requested positions',e.goal],['Push',e.menu[q]],['Actual next positions',e.actual[q]],['Noise at hidden site',e.noise[0]],['Noise at visible site',e.noise[1]]])+table(['Model','Forecast for push','Chosen push','Actual result','Excess loss'],names.map((l,j)=>[l,V(e.preds[j][q]),V(e.menu[e.choices[j]]),V(e.actual[e.choices[j]]),F(e.regret[j])]))+table(['Training step','Actual hidden position','Estimate from later evidence'],[1,128,1024,2047].map(i=>[i,V(r.states[i].slice(0,2)),V(r.estimated[i])]))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
