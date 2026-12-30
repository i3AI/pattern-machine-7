const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=Object.keys(R[0].motion.models),fmt=a=>a.map(x=>x.toFixed(3)).join(' · ')
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6]);options('model',K);$('model').value='4'
function draw(){
const w=W[$('world').value],r=R[$('item').value][w],i=$('sample').value,k=K[$('model').value],m=r.models[k],key=k.replace(/Memory|Linear/,'')
function plot(a,col){return '<polyline points="'+a.map((x,j)=>(20+50*j)+','+(100-90*x)).join(' ')+'" stroke="'+col+'" stroke-width="3" fill="none"/>'}
$('demo').innerHTML='<p>Question weights · '+fmt(r.query)+'</p><p>Input · '+(r.inputs[key]?fmt(r.inputs[key][i]):k==='constant'?'calibration mean':'hidden generator state')+'</p><svg viewBox="0 0 390 200" style="width:100%;max-width:520px" role="img" aria-label="Predicted and actual future averages"><path d="M10 100H380" stroke="#a6b2bc"/>'+plot(r.truth[i],'#13273c')+plot(m.pred[i],'#118875')+'</svg><p>Black · actual future averages. Teal · forecast. Channels 1 through 8 run left to right.</p>'
$('pairs').innerHTML=table(['Method','Predicted answer','Actual answer'],K.map(a=>[a,r.models[a].output[i].toFixed(4),r.answer[i].toFixed(4)]))
$('stats').innerHTML=table(['Method','Sensor error','Answer error','Passes / 20'],K.map(a=>[a,...['sens','task'].map(j=>(R.reduce((s,t)=>s+t[w].models[a][j],0)/R.length).toFixed(3)),R.filter(t=>t[w].models[a].transfer).length]))
}
for(const id of ['world','item','sample','model'])$(id).onchange=draw
draw()
