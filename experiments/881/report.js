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
const names=["Gain","Corr","Random","Ring","Local","Dense","Frozen"],phases=["36 · Before · Ink · hidden","36 · Before · Ink · prior","36 · Before · Code · hidden","36 · Before · Code · prior","36 · Before · Prose · hidden","36 · Before · Prose · prior","36 · Early · Ink · hidden","36 · Early · Ink · prior","36 · Early · Code · hidden","36 · Early · Code · prior","36 · Early · Prose · hidden","36 · Early · Prose · prior","36 · Recovered · Ink · hidden","36 · Recovered · Ink · prior","36 · Recovered · Code · hidden","36 · Recovered · Code · prior","36 · Recovered · Prose · hidden","36 · Recovered · Prose · prior","72 · Before · Ink · hidden","72 · Before · Ink · prior","72 · Before · Code · hidden","72 · Before · Code · prior","72 · Before · Prose · hidden","72 · Before · Prose · prior","72 · Early · Ink · hidden","72 · Early · Ink · prior","72 · Early · Code · hidden","72 · Early · Code · prior","72 · Early · Prose · hidden","72 · Early · Prose · prior","72 · Recovered · Ink · hidden","72 · Recovered · Ink · prior","72 · Recovered · Code · hidden","72 · Recovered · Code · prior","72 · Recovered · Prose · hidden","72 · Recovered · Prose · prior"]
options('scene',phases);options('sample',['First','Worst Gain']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
let list=h=>j==4?[]:j==5?a.obs.map((_,k)=>k).filter(k=>k!=a.site[h]):a.partners[j==6?4:j][h]
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Missing readings marked −1. Missing prior readings use running averages. Partner numbers start at zero.</p>'+signals([['Previous readings',a.prev],...(n('scene')%2?[]:[['Available readings',a.obs]]),['Forecast',p],['Actual',a.truth]])+table(['Sensor','Scored','Partners','Forecast','Actual'],p.map((y,h)=>[a.site[h],a.sel[h]?'yes':'',j==5?'All others':list(h).join(', '),F(y),F(a.truth[h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))+table(['Same lane','Gain','Corr','Random','Ring','Frozen'],[['Fraction',...avg(R.map(r=>r.rates[Math.floor(i/6)])).map(F)]])}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
