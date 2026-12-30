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
const names=['Local','Past Local','Full','Past Full','None','Label','Mean','Both']
options('scene',['Python','Images']);options('sample',['First late example','Worst Local far error']);options('lag',['Near','Far']);options('region',['Python','Images'].flatMap(t=>['Near','Far'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),h=n('lag')
$('io').innerHTML='<p>Return block '+a.t+', record '+a.j+'. The current reading and the model weights stay fixed.</p>'+signals([['Current public reading',a.h],['Actual compressed message',a.messages[0]],['Compressed message with older history',a.messages[1]]])+table(['Method','Extra input',0,1,2,3,4,5,6,7],[['Target','',...a.y[h].map(F)],...names.map((s,j)=>[s,j<4?V(a.messages[j]):['None',a.label,V(a.mean),a.label+' / '+V(a.mean)][j-4],...a.p[h][j].map(F)])])
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+'<p>Primary comparison above uses the last 64 blocks. History substitutions start there. Earlier scores for the two Past columns repeat the actual forecasts.</p>'+table(['Period',...names],[['First 16',...avg(R.map(x=>x.early[i])).map(F)],['Whole return',...avg(R.map(x=>x.full[i])).map(F)]])+table(['Slice',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
