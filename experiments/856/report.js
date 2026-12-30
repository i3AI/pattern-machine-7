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
const names=["Selected","Variance","Persist","Random","Slow","Fast","Direct","Zero"],phases=["Handwriting · decision regret","Handwriting · change error","Code · decision regret","Code · change error","Prose · decision regret","Prose · change error"]
options('scene',phases);options('sample',['First','Worst for Selected']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j], [b,c]=a.pair
$('io').innerHTML='<p>Block '+(a.i+1)+' · '+names[j]+' chose sensor '+(1+(p[b]>=p[c]?b:c))+' from '+(b+1)+' and '+(c+1)+'. Bars above the line indicate an increase.</p>'+signals([['Predicted changes',p],['Measured changes',a.truth]])+table(['Position','Prediction','Actual','Candidate'],p.map((y,h)=>[h+1,F(y),F(a.truth[h]),a.pair.includes(h)?'Yes':'']))+'<details><summary>Inputs at decision time</summary>'+signals([['Previous visible averages',a.state.slice(0,12)],['Earlier Fast averages',a.state.slice(12,24)],['Slow forecast',a.state.slice(24,36)],['Fast forecast',a.state.slice(36)]])+(j<6?signals([['Four inputs',a.channels[j]]]):'')+(j<4?'<p>Question numbers '+a.sel[j].map(z=>z<0?'unused':z+1).join(', ')+'</p>':'')+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
