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
const names=["Response","Passive","True","Direct","Base"],phases=["36 · Before · Ink · onset","36 · Before · Ink · following seven","36 · Before · Code · onset","36 · Before · Code · following seven","36 · Before · Prose · onset","36 · Before · Prose · following seven","36 · After · Ink · onset","36 · After · Ink · following seven","36 · After · Code · onset","36 · After · Code · following seven","36 · After · Prose · onset","36 · After · Prose · following seven","72 · Before · Ink · onset","72 · Before · Ink · following seven","72 · Before · Code · onset","72 · Before · Code · following seven","72 · Before · Prose · onset","72 · Before · Prose · following seven","72 · After · Ink · onset","72 · After · Ink · following seven","72 · After · Code · onset","72 · After · Code · following seven","72 · After · Prose · onset","72 · After · Prose · following seven"]
options('scene',phases);options('sample',['First','Worst Response']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Movement '+a.i+' · '+names[j]+'. Missing readings marked −1. The live forecast summarizes the preceding history. Commands and group signals are used only as indicated.</p>'+signals([['Live forecast',a.base],...(j<4?[['Commands',a.cmd]]:[]),...(j<3?[['Observed at onset',a.obs],['Peer signal at target sensors',a.msg[j]]]:[]),['Forecast',p],['Actual',a.truth]])+table(['Sensor','Scored','Forecast','Actual'],p.map((y,h)=>[a.site[h],a.sel[h]?'yes':'',F(y),F(a.truth[h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))+table(['Fraction with correct switch'],[[F(avg(R.map(r=>r.rates))[Math.floor(i/6)])]])}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
