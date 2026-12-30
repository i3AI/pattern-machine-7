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
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}
function dots(group,marked,h){
return '<svg role="img" aria-label="Measured groups and selected sites" viewBox="0 0 640 '+(20*Math.ceil(group.length/32))+'" width="100%" style="max-width:640px">'+group.map((v,j)=>'<circle cx="'+(10+20*(j%32))+'" cy="'+(10+20*Math.floor(j/32))+'" r="7" fill="'+['#269275','#e67722','#8261be','#13b6de','#c24b60','#938264','#3452ae','#969e1a'][v]+'" stroke="'+(j==h?'yellow':marked[j]?'#132442':'none')+'" stroke-width="3"><title>Site '+j+' · group '+v+'</title></circle>').join('')+'</svg>'
}


const arrays=['Live','Silent'],hs=['Now','One tick','Eight ticks'],keys=['Global','Random','Energy','Local gap','Old gap'],names=keys.flatMap(x=>[x+' choice',x+' local'])
options('scene',arrays.flatMap(x=>[x+' · no switch this tick',x+' · switch tick']));options('sample',['First','Largest follower loss relative to random local']);options('region',arrays.flatMap(a=>hs.flatMap(h=>['All','Follower','Independent','Leader','First eight · follower','Other ticks · follower'].map(x=>a+' '+h+' · '+x))));options('lag',hs)
options('point',['First scored site',...Array.from({length:256},(_,j)=>'Site '+j)]);options('policy',keys)
$('scene').value='1'
function draw(){
let r=R[n('seed')],s=n('scene'),a=r.samples[2*s+n('sample')],i=n('region'),h=n('lag'),j=n('point')?n('point')-1:a.order[0],b=n('policy'),panel=a.order.slice(0,64)
let colors=a.q[0].map((_,v)=>a.I[b].includes(v)?1:panel.includes(v)?0:7)
$('io').innerHTML='<p>Measured selections at tick '+a.t+' on array '+(a.live?'B':'A')+'. Orange marks eight readings, green the reserved panel and gray the remaining sites. Yellow outlines the query index on this grid.</p>'+dots(colors,[],j)+table(['Early site','Input','Response'],a.I[b].map((v,k)=>[v,V(a.x[b][k]),F(a.y[b][k])]))+'<p>Site '+j+' · query '+V(a.q[h][j])+' · measured answer '+F(a.target[h][j])+'. '+(s<2&&!h&&!panel.includes(j)?'Outside the scored panel.':'Scored.')+'</p>'+table(['Method','Eight early sites','References using warning','Forecast','Squared error'],names.map((v,k)=>[v,a.I[k>>1].join(' '),a.w[k].filter(Boolean).length,F(a.pred[h][k][j]),F((a.pred[h][k][j]-a.target[h][j])**2)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((a,k)=>[k,...a.map(F)]))
}
for(let id of ['scene','seed','sample','region','point','lag','policy'])$(id).onchange=draw
draw()
