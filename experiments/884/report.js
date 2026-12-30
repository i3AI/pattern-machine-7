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
const names=["Walk","One","Frozen","LiveRandom","Match","Chance","Type"],phases=["36 · Before · Ink","36 · Before · Code","36 · Before · Prose","36 · Early · Ink","36 · Early · Code","36 · Early · Prose","36 · Recovered · Ink","36 · Recovered · Code","36 · Recovered · Prose","72 · Before · Ink","72 · Before · Code","72 · Before · Prose","72 · Early · Ink","72 · Early · Code","72 · Early · Prose","72 · Recovered · Ink","72 · Recovered · Code","72 · Recovered · Prose"]
options('scene',phases);options('sample',['First','Worst Walk']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
let best=Math.max(...p),net=j==2?1:j==3?2:0
$('io').innerHTML='<p>Sensor '+a.i+'. '+names[j]+' scores for each label. Correct label '+a.truth+'. Error with fractional ties '+F(a.loss[j])+'. '+(j<4?'Contacts '+a.ports[net].join(', '):'')+'</p>'+signals([['Label scores',p]])+table(['Label','Anchor','Support','Chosen'],p.map((y,h)=>[h,a.anchor[h],F(y),y==best?'yes':'']))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Wrong fraction',...names],[['Type supplied',...avg(R.map(r=>r.same[i])).map(F)]])+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
