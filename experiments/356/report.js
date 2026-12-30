const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Remote','Oracle','Random','Mean','Full','LocalOnly','Residual'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('room',['A','B']);options('sample',['First','Worst Remote error','Largest gain over Full']);$('room').value='1'
function draw(){
 const j=+$('room').value,e=R[+$('item').value].examples[3*j+(+$('sample').value)]
 $('demo').textContent='Example '+(e.t+1)+'. Sound ['+vec(e.sound)+']. Initial room A model predicts '+F(e.first)+' here.'
 $('pairs').innerHTML=table(['Method','Forecast','Microphone','Squared error'],K.map((k,h)=>[k,F(e.pred[h]),F(e.truth),F(e.loss[h])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Source sensors',vec(e.x)],['Room sensors',vec(e.z)],...e.codes.map((v,i)=>[K[i],vec(v)])])
 $('stats').innerHTML=table(['Method','Room A','Room B'],K.map((k,h)=>[k,...[0,1].map(t=>{const a=R.reduce((s,r)=>s+r.score[t][h],0)/R.length;return F(a)+(t===j?'<div style="height:7px;background:#11867e;width:'+a*32+'px"></div>':'')})]))
}
for(const id of ['item','sample','room'])$(id).onchange=draw
draw()
