const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Center','Observe','Random-only','Frozen','Immediate','Full']
options('scene',['Delayed gauge predictions','Immediate body predictions']);options('sample',['Immediate decision','Delayed decision','Worst late delayed regret']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',["First half · delayed regret","First half · negative gauge value","First half · immediate regret","Second half · delayed regret","Second half · negative gauge value","Second half · immediate regret","New goals · regret","New goals · squared value error"])
function draw(){
let a=R[n('seed')].data[n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Decision '+a.t+'. '+(a.t%4?(a.coin?'Exploration for all except Immediate.':'Gauge goal except for Immediate.'):'All pursue body movement.')+' Choices use the whole menu. Predictions are for option '+(j+1)+'.</p>'+signals([['Action settings',a.x[j]],['Current gauge weights',a.goal],['Immediate body weights',a.g]])+(n('scene')?table(['Method','Initial state','Forecast','Actual body state','Chosen option'],names.map((s,k)=>[s,V(a.state[k]),V(a.body[k][j]),V(a.nxt[k][j]),1+a.pick[k]])):table(['Method','Forecast value','True value','Chosen option','Gauges from accumulated actions'],names.map((s,k)=>[s,F(a.p[k][j]),F(a.target[j]),1+a.pick[k],V(a.gauge[k])]))+table(['Option','True contribution'],a.target.map((v,k)=>[1+k,F(v)])))
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
