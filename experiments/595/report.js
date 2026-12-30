const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

const names=['Return','Fast','Slow','Half','Stale','Direct','Copy','Ideal'],ctx=['Steady · high noise','Steady · low noise','Reversing · high noise','Reversing · low noise']
options('seed',Array.from({length:12},(_,i)=>'World '+i));options('event',ctx);options('sample',['First scored','Largest Return regret'])
options('reference',['Return','Fast','Direct']);options('size',['Overall','High noise','Low noise',...ctx]);options('metric',['Prediction error','Decision regret']);$('metric').value='1'
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],e=r.samples[2*n('event')+n('sample')],p=n('size')*2+n('metric')
$('signals').innerHTML='<p>Tick '+e.t+' · measured signals. Bars show signed channel readings. Each vector has its own scale.</p>'+signals([['Previous',e.x[14]],['Latest',e.x[15]],['Earlier Slow forecast',e.prior[0]],['Correct clean target',e.target],['Noisy teaching signal received later',e.observed]])+'<p>Weights for Return, Stale, Direct · '+V(e.weights)+'</p>'+table(['Method','Forecast across channels','Direction chosen','Regret'],e.out.map((a,i)=>[names[i],V(a),e.choices[i]+1,F(e.regret[i])]))+'<details><summary>All measured inputs and choices</summary>'+table(['Time','Observed channels'],e.x.map((a,i)=>[e.t-15+i,V(a)]))+table(['Early message','Channel forecasts'],e.prior.map((a,i)=>[['Slow','Stale','Direct'][i],V(a)]))+table(['Direction','Candidate vector'],e.goal.map((a,i)=>[i+1,V(a)]))+'</details>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['seed','event','sample','size','metric','reference'])$(id).onchange=draw;draw()
