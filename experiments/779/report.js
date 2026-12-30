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
const names=["Shared","Separate","Shift","Mean","Private","Dense"],phases=["Ink 1 · one ahead","Ink 1 · four ahead","Prose 1 · one ahead","Prose 1 · four ahead","Ink 2 · one ahead","Ink 2 · four ahead","Prose 2 · one ahead","Prose 2 · four ahead","Ink 3 · one ahead","Ink 3 · four ahead"]
options('scene',phases);options('sample',['First query','Largest error for first method']);options('lag',names);options('region',phases)
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),v=R.map(x=>x.cost[i]),u=j==0?[0]:j==1?(a.d==1?[2,3]:[4,5]):j==2?[1]:[]
$('io').innerHTML='<p>Input '+(a.t+1)+' · '+names[j]+'. Bars scale independently.</p>'+signals([['Sender A',a.x[0]],['Sender B',a.x[1]],['Recipient A',a.local[0]],['Recipient B',a.local[1]]])+(u.length?table(['Sender A','Sender B','Relay'],u.map(t=>[...a.z[t].map(F),F(a.a[t])])):j==3?'<p>Average sent '+F(avg(a.center).reduce((s,x)=>s+x,0)/4)+'</p>':'')+table(['Recipient','Local forecast','Final forecast','Outcome'],a.true.map((t,k)=>[(k<4?'A':'B')+(k%4+1),F(a.base[Math.floor(k/4)][k%4]),F(a.pred[j][k]),F(t)]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
