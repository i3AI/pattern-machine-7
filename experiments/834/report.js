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
const names=["Recursive","Flat","Surface","Pair","Backoff"],phases=["Ink · unfamiliar","Ink · all","Code · unfamiliar","Code · all"]
options('scene',phases);options('sample',['First','Worst for Recursive']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],binary=x=>x.toString(2).padStart(8,'0'),top=p.map((_,h)=>h).sort((b,c)=>p[c]-p[b]).slice(0,6)
$('io').innerHTML='<p>Target '+a.i+' · '+names[j]+' · input '+a.x.join(' / ')+' · observed '+a.truth+' with probability '+F(p[a.truth])+'.</p>'+table(['Input','Eight bits'],a.x.map(x=>[x,binary(x)]))+'<p>Predictive pair labels '+a.labels.join(' and ')+'. Surface labels '+a.surface.join(' and ')+'. Final label '+(j<4?a.code[j]:'not used')+'.</p>'+signals([['Top six probabilities',top.map(h=>p[h])]])+table(['Predicted symbol','Bits','Probability'],top.map(h=>[h,binary(h),F(p[h])]))+'<details><summary>All 256 probabilities</summary>'+table(['Symbol','Probability'],p.map((x,h)=>[h,F(x)]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream','Examples',...names],v.map((w,j)=>[j,R[j].counts[i],...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
