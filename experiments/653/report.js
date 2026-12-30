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


const names=['Reuse','Raw','Rotate','Pooled','Source','Both','Previous','Fresh'],hs=['Next','Gap']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4']);options('sample',['First scored','Worst gap block relative to Source']);options('lag',hs)
options('region',['All','Return','Original','Interleaved','Order change','Same order'].flatMap(v=>['Text','Handwriting'].flatMap(s=>hs.map(h=>s+' · '+v+' · '+h))))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),h=n('lag'),a=r.samples[2*s+n('sample')],i=n('region'),t=a.t
let plot='<svg viewBox="0 0 768 94" width="100%" role="img" aria-label="Source, order and chosen memory over time">'+r.trace.map((v,j)=>'<rect x="'+4*j+'" y="0" width="4" height="12" fill="'+(r.src[j]?'#735eac':'#2d9389')+'"/><rect x="'+4*j+'" y="16" width="4" height="12" fill="'+(r.order[j]?'#d79621':'#b6c9cc')+'"/><circle cx="'+(4*j+2)+'" cy="'+(36+10*v[0][0])+'" r="2" fill="'+(v[0][1]?'#cb4a29':'#188783')+'"/>').join('')+'<rect y="0" x="'+(4*t-1)+'" width="6" height="92" fill="none" stroke="#222"/></svg>'
$('io').innerHTML='<p>Measured assignments. Top strip shows text in teal and handwriting in purple. Gold below marks interleaving. Each dot marks one of six memories, with red for a new admission. The outline marks block '+t+'.</p>'+plot+'<p>First test query in this block. Four groups of four inputs follow a constant. For a gap the last two groups come after the missing reading.</p>'+signals([['Inputs',a.q[h]],['Correct reading',a.y]])+table(['Model','Slot','Forecast','Error per coordinate'],names.map((v,j)=>[v,j<6?a.chosen[j][0]:'—',V(a.pred[h][j]),F(a.pred[h][j].reduce((sum,x,l)=>sum+(x-a.y[l])**2,0)/4)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
