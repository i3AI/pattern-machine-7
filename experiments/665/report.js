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


const names=['Protected','Open','Raw','Random','Last','Privileged','Bias'],hs=['24 inputs','96 inputs']
options('scene',hs);options('sample',['First','Largest protected error']);options('lag',['Visit 3','Visit 4','Visit 5','Visit 6']);$('lag').value='3'
options('region',hs.flatMap(v=>['Late · both','Early · both','Late · A','Late · B',...Array.from({length:6},(_,j)=>'Fast · visit '+(j+1))].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),a=r.data[s][2*n('lag')+n('sample')],i=n('region')
$('io').innerHTML='<p>Block '+a.t+', window pair '+(a.i+1)+'. At the last observed tick the fast models forecast A at 2 and 8 ticks, then B at 2 and 8 ticks. Each bar plot has its own scale.</p>'+signals([['Sensor input at that tick',a.x],['Fast outcomes',a.target]])+table(['Fast sender','Message','Four predictions'],a.z.map((v,j)=>[names[j],V(v),V(a.f[j])]))+signals([['Protected · mean squares before bias',a.a[0].slice(0,4)],['Next window · actual A and B energy',a.y]])+table(['Slow reader','Forecast A and B','Squared error averaged over A and B'],a.p.map((v,j)=>[names[j],V(v),F(v.reduce((s,x,l)=>s+(x-a.y[l])**2,0)/2)]))+'<details><summary>All slow inputs including constant 1</summary>'+table(['Reader','Input'],a.a.map((v,j)=>[names[j],V(v)]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=i%10<4?compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)])):table(['World','Protected A','Protected B','Open A','Open B','Zero A','Zero B'],[avg(values),...values].map((v,j)=>[j?j-1:'Mean',...v.slice(0,6).map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
