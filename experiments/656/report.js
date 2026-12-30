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


const names=['Probe','History','Direct','Mean','Random','Late','Local'],hs=['Text','Handwriting']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4']);options('sample',['First scored','Largest batch loss against Direct']);options('lag',['Before silence','During silence','After return']);$('lag').value='1'
options('region',['Silence','Before silence','Return','First silence','Second silence'].flatMap(v=>hs.map(h=>h+' · '+v)))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),h=n('lag'),a=r.samples[6*s+2*h+n('sample')],i=n('region')
let plot='<svg viewBox="0 0 1228 176" width="100%" role="img" aria-label="Active slot of both local learners">'+[0,1,2,3].map(j=>'<rect x="'+(j*307+224)+'" y="'+((k+Math.floor(j/2))%2*88)+'" width="64" height="88" fill="#e6c9b3"/>').join('')+[0,1].map(b=>'<path d="'+r.trace.map((v,j)=>(j?'L':'M')+j+' '+(12+88*b+12*v[b])).join(' ')+'" fill="none" stroke="'+(b?'#966528':'#16837b')+'" stroke-width="2"/>').join('')+'<path d="M'+(307*s+Math.floor((a.t%3072-2)/10))+' 0v176" stroke="#d34f23" stroke-width="3"/></svg>'
$('io').innerHTML='<p>Measured slot choices over four visits. Top is the even sensor and bottom the odd sensor. Shading marks silence. Red marks the batch. First query at tick '+a.t+', '+hs[(k+s)%2]+', predicting the '+(a.d?'odd':'even')+' positions.</p>'+plot+signals([['Sender reading',a.f[0].slice(1,5)],['Mean predicted answer to four probes',a.msg],['Correct receiver reading',a.target]])+(a.q?'<p>Local inputs including constant '+V(a.q)+'</p>':'<p>No current receiver inputs. Local uses its historical average.</p>')+table(['Model','Link alone','Final prediction','Squared error'],names.map((v,j)=>[v,j==6?'—':V(a.plain[j]),V(a.pred[j]),F(a.pred[j].reduce((sum,x,l)=>sum+(x-a.target[l])**2,0)/4)]))+'<details><summary>Measured link inputs including products and padding</summary>'+table(['Model','Inputs'],a.f.map((v,j)=>[names[j],V(v)]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
