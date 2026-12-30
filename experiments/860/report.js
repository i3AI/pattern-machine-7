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
const names=["Forecast","Sensory","Pool","Local","Given"],phases=["3 sites · first 32 frames · frame","3 sites · first 32 frames · block average","3 sites · later · frame","3 sites · later · block average","12 sites · first 32 frames · frame","12 sites · first 32 frames · block average","12 sites · later · frame","12 sites · later · block average"]
options('scene',phases);options('sample',['First','Worst for Forecast']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],q=a.inputs[j]
$('io').innerHTML='<p>Block '+(a.i+1)+' · site '+(a.j+1)+' · '+(n('scene')%2?'block average':'frame '+(a.t+1))+'. The weights below apply after this block. They do not determine its earlier forecasts.</p>'+signals([['Share of the partner contribution by site',a.links[j]],['Prediction',p],['Actual',a.truth]])+table(['Position','Forecast','Answer'],p.map((y,h)=>[h+1,F(y),F(a.truth[h])]))+'<details><summary>Observed history and partner sources</summary>'+signals([['Older input at block start',q.slice(0,12)],['More recent input',q.slice(12,24)],['Own earlier prediction',q.slice(25,37)],['Incoming prediction',q.slice(37)]])+table(['Site','Source','Partner weight'],a.sources.map((s,h)=>[h+1,['Handwriting','Code','Prose'][s],F(a.links[j][h])]))+table(['Frame','Visible values before this prediction'],a.view.slice(0,a.t).map((z,h)=>[h+1,z.map(x=>x<0?'–':F(x)).join(' ')]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
