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


const names=['Aligned','Direct','Frozen','Stale','Raw','Zero'],hs=['24 inputs','96 inputs'],visits=['5 · binary A','6 · binary B','7 · rotation A','8 · rotation B']
options('scene',hs);options('sample',['First','Worst B forecast by Aligned']);options('lag',visits)
options('region',hs.flatMap(v=>['Pooled inactive B','C energy','C vertical',...visits.flatMap(x=>['Forecast A','Forecast B','Present A','Present B'].map(q=>x+' · '+q))].map(h=>v+' · '+h)));$('region').value='23'
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),a=r.data[s][2*n('lag')+n('sample')],i=n('region'),b=i%19
$('io').innerHTML='<p>Block '+a.t+', tick '+a.j+'. Current positions are horizontal for A then B. Forecasts are horizontal at 2 and 8 ticks for A then B. Bars use independent scales.</p>'+signals([['Sensor input',a.x],['Aligned · message',a.io[0].z],['Aligned · predicted message at 8 ticks',a.latent[0][1]],['Actual message at 8 ticks',a.truth[1]]])+table(['Method','Current positions','Four forecasts'],[['Actual',V([a.c[0],a.c[2]]),V(a.target)],...names.map((v,j)=>[v,j===1?'—':V(a.now[j]),V(a.p[j])])])+'<details><summary>Temporal predictions and C readers</summary><p>Temporal inputs are the Aligned message for Aligned, Frozen and Stale, and the sensor input for Raw. C uses the window pair containing this tick.</p>'+table(['Method','Delay','Prediction','Target'],[0,2,3,4].flatMap((v,j)=>[0,1].map(h=>[names[v],[2,8][h],V(a.latent[j][h]),V([a.truth,a.truth,a.truth,a.future][j][h])])) )+table(['Method','Message','Energy input','Energy forecast / actual','Vertical forecast / actual'],a.io.map((v,j)=>['Shared',V(v.z),V(v.a),F(v.p)+' / '+F(v.y),F(v.h)+' / '+F(v.q)]))+'</details>'
let values=R.map(x=>x.cost[i]),keep=b===1||b===2?[0]:(b+3)%4<2?[0,2,3,4,5]:[0,1,2,3,4,5],pick=x=>keep.map(j=>x[j])
$('scores').innerHTML=(b===1||b===2?'<p>Shared mean '+F(avg(values)[0])+'</p>':compare(pick(avg(values)),pick(DATA.stats[i]),pick(names)))+table(['World',...(b===1||b===2?['Shared']:pick(names))],values.map((v,j)=>[j,...pick(v).map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
