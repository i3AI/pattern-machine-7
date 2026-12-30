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
const names=["Network","Self","RandomNet","Global","Smooth","Last","Chance"],phases=["36 · Before · Ink · remaining error","36 · Before · Ink · risk error","36 · Before · Code · remaining error","36 · Before · Code · risk error","36 · Before · Prose · remaining error","36 · Before · Prose · risk error","36 · Early · Ink · remaining error","36 · Early · Ink · risk error","36 · Early · Code · remaining error","36 · Early · Code · risk error","36 · Early · Prose · remaining error","36 · Early · Prose · risk error","36 · Recovered · Ink · remaining error","36 · Recovered · Ink · risk error","36 · Recovered · Code · remaining error","36 · Recovered · Code · risk error","36 · Recovered · Prose · remaining error","36 · Recovered · Prose · risk error","72 · Before · Ink · remaining error","72 · Before · Ink · risk error","72 · Before · Code · remaining error","72 · Before · Code · risk error","72 · Before · Prose · remaining error","72 · Before · Prose · risk error","72 · Early · Ink · remaining error","72 · Early · Ink · risk error","72 · Early · Code · remaining error","72 · Early · Code · risk error","72 · Early · Prose · remaining error","72 · Early · Prose · risk error","72 · Recovered · Ink · remaining error","72 · Recovered · Ink · risk error","72 · Recovered · Code · remaining error","72 · Recovered · Code · risk error","72 · Recovered · Prose · remaining error","72 · Recovered · Prose · risk error"]
options('scene',phases);options('sample',['First','Worst Network']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
let q=j==2?2:0
$('io').innerHTML='<p>Group '+a.i+' · '+names[j]+'. Risk is the expected squared error in the next eight frames. A check fraction between zero and one represents a tie.</p>'+signals([['Predicted risk',p],['Actual error',a.truth],['Fraction checked',a.pick[j]]])+table(['Sensor','Short history','Long history','Partners','Check'],a.site.map((s,h)=>[s,F(a.x[s][0]),F(a.x[s][1]),j==0||j==2?a.q[q][h].join(', '):j==3?'Global':'–',F(a.pick[j][h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
