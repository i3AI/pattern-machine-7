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
const names=['Explore','Greedy','Random','Tutor','Local']
options('scene',['Code','Image']);options('sample',['First','Worst Explore on new common view']);options('lag',names);options('region',["Original · Code · Common","Original · Code · Actual","Original · Image · Common","Original · Image · Actual","New · Code · Common","New · Code · Actual","New · Image · Common","New · Image · Actual","Return · Code · Common","Return · Code · Actual","Return · Image · Common","Return · Image · Actual"])
const view=j=>j?'Last':'First'
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Visit '+(a.t+1)+', group '+(a.j+5)+'. The new question asks for the last reading. Bars scale separately for each row. The numbers are the recorded values.</p>'+signals([['Current average',a.mean],['Common detail · '+view(a.probe),a.both[a.probe]],['Actual detail · '+view(a.act[j]),a.both[a.act[j]]]])+table(['Next group','Common prediction','Actual prediction','Target'],a.y.map((v,k)=>[view(k),V(a.p[0][k][j]),V(a.p[1][k][j]),V(v)]))+'<h3>Training pairs before the question changed</h3>'+table(['Current → next','First','Last'],r.counts[43][j].map((z,k)=>[view(k),...z]))+'<details><summary>Four earlier averages</summary>'+a.past.map(v=>'<p>'+V(v)+'</p>').join('')+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Slice',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
