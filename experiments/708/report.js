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
const names=['Sum','Periodic','Peak','One','Local','Mean','Delay','Flat'],src=['Python','Image scans']
options('scene',src);options('sample',['Position 33','Largest long error']);options('lag',['Next tick','Ticks 9–16']);options('region',src.flatMap(t=>['Next tick','Ticks 9–16'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),h=n('lag')
function timing(e){return '<svg viewBox="0 0 512 34" role="img" aria-label="Messages by level">'+e.map((level,k)=>level.map(j=>'<rect x="'+(j*2)+'" y="'+(k*16)+'" width="2" height="12" fill="'+(k?'#b85c33':'#008576')+'"/>').join('')).join('')+'<path d="M'+(2*a.j)+' 0v34" stroke="black"/></svg>'}
$('io').innerHTML='<p>Measured events in return block '+a.t+'. Green marks the first level and orange the second. The black line marks tick '+a.j+'. Events to its right took place later.</p>'+a.events.map((e,j)=>names[j]+timing(e)).join('')+signals([['Current eight readings',a.x],['Returned forecast used by Sum',a.inputs[0]]])+table(['Model',...a.x.map((_,j)=>'Channel '+j)],[['Target',...a.y[h].map(F)],...names.map((s,j)=>[s,...a.p[j][h].map(F)])])+'<details><summary>Additional inputs for each model</summary>'+table(['Model','Values'],names.map((s,j)=>[s,a.inputs[j].length?V(a.inputs[j]):'Current only']))+'</details>'+table(['Clock','First level','Second level'],r.counts[d][1].map((u,j)=>[names[j],...u]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Period',...names],[['First visit','first'],['First 8 blocks back','early'],['Last 34 blocks','late']].map(([v,k])=>[v,...avg(R.map(x=>x[k][i])).map(F)]))+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
