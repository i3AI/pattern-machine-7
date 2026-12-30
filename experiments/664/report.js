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


const names=['Direction','Open','Permanent','Magnitude','Told','Flat'],hs=['24 inputs','96 inputs'],periods=['1 · A','2 · B','3 · A','4 · A revised','5 · B','6 · B revised','7 · A revised']
options('scene',hs);options('sample',['First','Largest missed value']);options('lag',periods);$('lag').value='5';$('scene').value='1';$('seed').value='7'
options('region',hs.flatMap(v=>['Active','Inactive','Missed value',...[...periods,...[2,4,6].map(j=>'Return '+periods[j])].flatMap(p=>['Error A','Error B','Missed value'].map(h=>p+' · '+h))].map(h=>v+' · '+h)));$('region').value='35'
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),u=r.data[s],a=u.samples[2*n('lag')+n('sample')],i=n('region')
let marks=(x,y,c)=>'<rect x="'+(x*720/u.trace.length)+'" y="'+y+'" width="2" height="18" fill="'+c+'"/>'
$('io').innerHTML='<p>Measured switches. Top row marks reader changes in green and target changes in orange. The lower two rows show when Direction protected the first and second messages.</p><svg viewBox="0 0 720 68" width="100%">'+u.end.slice(0,6).map((v,j)=>marks(v,0,[2,4].includes(j)?'#b85c33':'#008576')).join('')+u.trace.map((row,t)=>row[0].map((v,j)=>v?marks(t,23+22*j,'#5566aa'):'').join('')).join('')+'</svg><p>Block '+a.t+', observation '+a.j+'. Forecasts and outcomes show A at 2 and 8 ticks, then B at 2 and 8 ticks. The larger middle forecast wins. Each plot uses its own scale.</p>'+signals([['Direction · lower message',a.lower],['Direction · upper message',a.z[0]],['Actual outcomes',a.y]])+table(['Method','Four numbers sent','Predicted outcomes','Pick','Missed value'],names.map((v,j)=>[v,V(a.z[j]),V(a.p[j]),a.choice[j]?'B at 2':'A at 8',F(Math.max(...a.y.slice(1,3))-a.y[1+a.choice[j]])]))+'<details><summary>Sensor values</summary><p>'+V(a.x)+'</p></details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
