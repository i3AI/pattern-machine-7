const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','Slice'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'Slice '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Lookahead','Greedy','Random','Mix','Coverage','Separate','Full','Base'],src=['Python','Image scans']
options('scene',src);options('sample',['First block','Worst Lookahead choice']);options('lag',['Current goal','Reserved goal']);options('region',src.flatMap(t=>['Current regret','Current squared error','Reserved regret','Reserved squared error'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],d=n('scene'),h=n('lag'),a=r.data[d][h][n('sample')],i=n('region'),v=a.target
$('io').innerHTML='<p>Return block '+a.t+', record '+a.j+'. Only the requested reading reaches each decision. Available channels are numbered 0 to 7.</p>'+signals([['Prior reading',a.h],['Goal',a.g],['Final reading revealed to the evaluator',a.z],['Estimated immediate values',a.value],['Bonus for learning, omitted for reserved goals',a.bonus]])+table(['Method','Channel','Reading','Prediction','Answer','Regret'],names.map((s,j)=>[s,a.ix[j]<0?'none':a.ix[j],a.ix[j]<0?'—':F(a.seen[j]),F(a.p[j]),F(v),F(Math.abs(v)-(a.p[j]>=0?v:-v))]))+'<h3>Purchases for current goals on this return</h3>'+table(['Method',...Array.from({length:8},(_,j)=>j)],names.map((s,j)=>[s,...r.counts[d][1][j]]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Period',...names],[['First visit','first'],['First 16 blocks back','early'],['Last 64 blocks','late']].map(([v,k])=>[v,...avg(R.map(x=>x[k][i])).map(F)]))+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
