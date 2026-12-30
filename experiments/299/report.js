const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=Object.keys(R[0].motion.models),fmt=a=>a.map(x=>x.toFixed(3)).join(' · '),dot=(a,b)=>a.slice(0,8).reduce((s,x,j)=>s+x*b[j],0)
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4]);options('model',K);$('model').value='1'
function draw(){
const w=W[$('world').value],r=R[$('item').value][w],i=$('sample').value,k=K[$('model').value],m=r.models[k]
function plot(a,col){return '<polyline points="'+a.map((x,j)=>(18+42*j+(j>=8?30:0))+','+(106-86*x)).join(' ')+'" stroke="'+col+'" stroke-width="3" fill="none"/>'}
$('demo').innerHTML='<p>Black shows actual readings. Teal shows the forecast. Each half has eight channels.</p><svg viewBox="0 0 700 218" width="100%" role="img" aria-label="Measured and predicted outcomes"><path d="M10 106H690M348 10V190" stroke="#a6b2bc"/>'+[0,8].map(j=>'<g transform="translate('+(j?366:0)+' 0)">'+plot(r.truth[i].slice(j,j+8),'#13273c')+plot(m.pred[i].slice(j,j+8),'#118875')+'</g>').join('')+'<text x="60" y="213">Average at ticks 9–16</text><text x="490" y="213">Tick 6</text></svg><p>Question weights · '+fmt(r.query)+'</p>'
$('detail').innerHTML='<p style="overflow-wrap:anywhere">Memory address · '+(r.inputs[k]?fmt(r.inputs[k][i]):'No input needed')+'</p>'+table(['Next local input','Predicted','Actual'],Object.entries(r.local).map(([name,v])=>[name,fmt(v.pred[i]),fmt(v.actual[i])]))+'<p>The slow target is a block of averaged fast messages. The other targets are sensor readings.</p>'
$('pairs').innerHTML=table(['Address','Predicted weighted answer','Actual answer'],K.map(a=>[a,dot(r.models[a].pred[i],r.query).toFixed(4),dot(r.truth[i],r.query).toFixed(4)]))
$('stats').innerHTML=table(['Method','Mean 9–16','Weighted answer','Tick 6','All three / 20'],K.map(a=>[a,...[0,1,2].map(j=>(R.reduce((s,t)=>s+t[w].models[a][$('score').value][j],0)/20).toFixed(5)),R.filter(t=>Math.max(...t[w].models[a].relative)<=.8).length]))
}
for(const id of ['world','item','sample','model','score'])$(id).onchange=draw
draw()
