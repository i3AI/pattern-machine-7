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
const names=["Relay","One","Delay","Average","Wide","Random","Original"],phases=["36 · Before · Ink · all hidden","36 · Before · Ink · four silent","36 · Before · Code · all hidden","36 · Before · Code · four silent","36 · Before · Prose · all hidden","36 · Before · Prose · four silent","36 · Early · Ink · all hidden","36 · Early · Ink · four silent","36 · Early · Code · all hidden","36 · Early · Code · four silent","36 · Early · Prose · all hidden","36 · Early · Prose · four silent","36 · Recovered · Ink · all hidden","36 · Recovered · Ink · four silent","36 · Recovered · Code · all hidden","36 · Recovered · Code · four silent","36 · Recovered · Prose · all hidden","36 · Recovered · Prose · four silent","72 · Before · Ink · all hidden","72 · Before · Ink · four silent","72 · Before · Code · all hidden","72 · Before · Code · four silent","72 · Before · Prose · all hidden","72 · Before · Prose · four silent","72 · Early · Ink · all hidden","72 · Early · Ink · four silent","72 · Early · Code · all hidden","72 · Early · Code · four silent","72 · Early · Prose · all hidden","72 · Early · Prose · four silent","72 · Recovered · Ink · all hidden","72 · Recovered · Ink · four silent","72 · Recovered · Code · all hidden","72 · Recovered · Code · four silent","72 · Recovered · Prose · all hidden","72 · Recovered · Prose · four silent"]
options('scene',phases);options('sample',['First','Worst Relay']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Missing measurements are marked −1. The table shows the Relay messages for comparison. Random uses a different graph.</p>'+signals([['Current measurements',a.obs],['Forecast',p],['Actual',a.truth]])+table(['Sensor','Scored','Partners','Relay messages'],p.map((v,h)=>[a.site[h],a.sel[h]?'yes':'',(j==5?a.random:a.partners)[h].join(', '),V(a.msg[h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
