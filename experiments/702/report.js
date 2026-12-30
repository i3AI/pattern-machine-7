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
const names=['Error','Raw','Random','Prior','Winner','Pooled','Recent','Label','Fresh'],src=['Prose','Code','Pixels'],hz=['Next symbol','Steps 9–16']
options('scene',src);options('sample',['First group, position 50','Worst immediate error']);options('lag',hz);options('region',src.flatMap(s=>hz.map(h=>s+' · '+h)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],h=n('lag'),i=n('region'),b=Math.floor(i/2),k=i%2
let strip=(j)=>'<svg role="img" aria-label="Memory selected for writing in each group" viewBox="0 0 576 24">'+d.trace.map((v,t)=>'<rect x="'+(3*t)+'" y="2" height="20" width="'+(t%32===31?1:3)+'" fill="'+['#007c78','#efa63a','#9554ab','#345cb5'][v[1][j]]+'"><title>Group '+t+' · memory '+v[1][j]+'</title></rect>').join('')+'</svg>'
$('io').innerHTML='<p>Measured memory choices for writing, from left to right. Each band spans six visits. Green, gold, purple and blue stand for slots 0 to 3. Numbers are private to each method.</p><p>'+d.order.concat(d.order).map(i=>src[i]).join(' → ')+'</p>'+[0,1,4,7].map(j=>names[j]+strip(j)).join('')+'<p>Return group '+a.t+', position '+a.j+'. The 32 most recent values were '+a.history.join(' ')+'. The next 16 were '+a.future.join(' ')+'.</p>'+table(['Method','Read slot','Write slot'],names.map((v,j)=>[v,...a.route.map(s=>[5,6,8].includes(j)?'single':s[j])]))+table(['Symbol','Target',...names],a.y[h].map((v,j)=>[j,F(v),...a.p[h].map(p=>F(p[j]))]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+'<h3>Loss over time</h3>'+table(['Period',...names],[['First visit',x=>x.full[b][0][k]],['First four groups back',x=>x.early[b][k]],['Last half back',x=>x.late[b][k]]].map(([label,fn])=>[label,...avg(R.map(fn)).map(F)]))+'<h3>Whole return by slice</h3>'+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
