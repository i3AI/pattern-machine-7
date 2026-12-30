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
const names=['Upper','Raw','Near','Far','Now','Pool','Flat','History','Constant','Direct']
const tasks=['New code','Return'].flatMap(t=>['Prose','Python','Pixels'].map(s=>t+' · '+s))
options('scene',tasks);options('sample',['Position 50','Largest Upper error']);options('lag',Array.from({length:8},(_,i)=>i===0?'Current':'Earlier by '+i));options('region',tasks)
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],i=n('region'),[u,v]=a.p[7-n('lag')]
$('io').innerHTML='<p>Block '+a.t+', position '+a.j+'. The eight symbols ending here were '+a.history.join(' ')+'.</p><p>The following 16 symbols were <b>'+a.future[0]+'</b> '+a.future.slice(1,8).join(' ')+' | <b>'+a.future.slice(8).join(' ')+'</b>. Compare the first bold symbol with each of the last eight.</p>'+table(['Reader','Predicted fraction','Actual fraction'],names.map((name,j)=>[name,F(a.out[j]),F(a.answer)]))+'<p>Lower forecasts in symbol order 0 to 15. Each chart scales to its largest value.</p>'+signals([['Next symbol',u],['Steps 9 to 16',v]])+'<p>Actual next symbol for this forecast was '+a.history.concat(a.future)[8-n('lag')]+'. The eight later symbols were '+a.history.concat(a.future).slice(16-n('lag'),24-n('lag')).join(' ')+'.</p>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+'<h3>Final half of this visit</h3>'+table(names,[avg(R.map(x=>x.late[i])).map(F)])+'<h3>Whole visit by slice</h3>'+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
