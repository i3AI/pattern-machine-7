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
const names=['Shared','Local','Far','Wrong','Variance','Random','Full','None'],src=['Python','Images']
options('scene',src);options('sample',['First forecast','Worst Shared far error']);options('lag',['Near','Far']);options('region',src.flatMap(t=>['Near','Far'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),h=n('lag')
$('io').innerHTML='<p>How far Shared moved from Local during this return. Zero at the bottom means the same two directions. One at the top means no overlap.</p><svg viewBox="0 0 384 84" role="img" aria-label="Distance between compressed representations"><path d="M0 82H384" stroke="gray"/><polyline points="'+r.distance[d].map((v,j)=>(j*3)+','+(82-80*v)).join(' ')+'" stroke="#008576" fill="none"/></svg><p>Block '+a.t+', record '+a.j+'. Both readers receive the public eight values and the same message.</p>'+signals([['Public values',a.h],['Slow forecast before compression',a.z]])+table(['Model','Message',0,1,2,3,4,5,6,7],[['Target','',...a.y[h].map(F)],...names.map((s,j)=>[s,V(a.messages[j])||'—',...a.p[h][j].map(F)])])
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Period',...names],[['First 16 blocks',...avg(R.map(x=>x.early[i])).map(F)],['Last 64 blocks',...avg(R.map(x=>x.late[i])).map(F)]])+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
