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


const names=['Reliability','Correlation','Average','First','Physical','Mean'],hs=['Code','Handwriting']
options('scene',['Code · first','Handwriting · first','Code · return','Handwriting · return']);options('sample',['First','Largest loss vs Physical across twelve paths']);options('lag',['Three paths','Twelve paths'])
options('region',['Both visits','First visit','Return'].flatMap(v=>hs.flatMap(h=>[3,12].map(b=>h+' · '+v+' · '+b))))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),a=r.samples[2*s+n('sample')],i=n('region'),b=n('lag'),q=r.options[b],z=r.routes[s]
let best=g=>q.reduce((h,j)=>g[j]>g[h]?j:h,q[0])
let plot='<svg viewBox="0 0 530 '+(24*q.length)+'" width="100%" role="img" aria-label="Reliability scores by path">'+q.map((j,l)=>'<text x="0" y="'+(24*l+16)+'">'+j+(j==r.h?' (true)':'')+'</text><rect x="94" y="'+(24*l+2)+'" width="'+(370*Math.max(0,z.gain[j])/Math.max(.01,...z.gain))+'" height="17" fill="'+(j==best(z.gain)?'#117767':'#a3c5c3')+'"/><text x="470" y="'+(24*l+16)+'">'+z.gain[j].toFixed(3)+'</text>').join('')+'</svg>'
$('io').innerHTML='<p>Measured reliability scores. Dark teal is the chosen route. True marks the middle sensor from the same stream. Correlation chooses '+best(z.corr)+'. Target number '+(a.i+1)+' of 512. Sender '+V(a.x.slice(1,5))+'. Correct reading '+V(a.target)+'.</p>'+plot+table(['Method','Prediction','Squared error'],names.map((v,j)=>[v,V(a.pred[b][j]),F(a.pred[b][j].reduce((sum,x,l)=>sum+(x-a.target[l])**2,0)/4)]))+'<details><summary>Every candidate path</summary>'+table(['Path','Correlation score','Predicted middle reading','Predicted target'],q.map(j=>[j,F(z.corr[j]),V(a.mid[j].slice(1,5)),V(a.paths[j])]))+'<p>Middle readings were absent. Only the final answer was scored.</p></details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
