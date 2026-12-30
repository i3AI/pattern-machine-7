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


const names=['Joint','Separate','Linear','Late','Context','Local','Real B','Paired'],hs=['Code','Handwriting']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4']);options('sample',['First scored','Largest batch loss vs Linear'])
options('region',['All','First','Return'].flatMap(v=>hs.map(h=>h+' · '+v)))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),a=r.samples[2*s+n('sample')],i=n('region')
let plot='<svg viewBox="0 0 1216 156" width="100%" role="img" aria-label="Observed sensor pairs">'+r.trace.map((v,j)=>[v[0],...(j%304>=224&&j%304<288?[]:[1])].map(b=>'<rect x="'+j+'" y="'+(52*b)+'" width="1.2" height="42" fill="'+['#14756c','#8b83b8','#ce7b25'][b]+'"/>').join('')).join('')+'<path d="M'+(304*s+Math.floor(a.t%3072/10))+' 0v156" stroke="#111" stroke-width="4"/></svg>'
$('io').innerHTML='<p>Measured availability across four visits. Rows A, B and C run from top to bottom. Black marks the selected batch. Tick '+a.t+', '+hs[(k+s)%2]+', '+(a.s?'C to A':'A to C')+'.</p>'+plot+signals([['Actual sender',a.m.slice(1,5)],['Predicted B',a.z.slice(1,5)],['Actual B hidden from the learner',a.b.slice(1,5)],['Correct outer reading',a.target]])+table(['Model','Prediction','Squared error'],names.map((v,j)=>[v,V(a.pred[j]),F(a.pred[j].reduce((sum,x,l)=>sum+(x-a.target[l])**2,0)/4)]))+'<details><summary>Full messages and comparison inputs</summary>'+table(['Input or output','Values'],[['Sender',a.m],['Predicted B',a.z],['Real B diagnostic',a.b],['Late sender',a.late],['Context only',a.ctx]].map(([v,q])=>[v,V(q)]))+'</details>'
let values=R.map(x=>x.cost[i])
let e=R.flatMap(x=>x.edges.filter((v,j)=>(x.k+j)%2==i%2&&(i<2||Math.floor(j/2)==Math.floor(i/2)-1)))
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Trained link','Link error','Historical mean error'],['Before · outer to B','Before · B to outer','After · outer to B','After · B to outer'].map((v,j)=>{let a=avg(e.map(q=>q[j>>1][j%2]));return [v,F(a[0]/a[2]),F(a[1]/a[2])]}))+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','region'])$(id).onchange=draw
draw()
