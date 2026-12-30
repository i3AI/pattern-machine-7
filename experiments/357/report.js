const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Return','Shuffle','Fixed','Scalar','Central','Oracle'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('room',['A','B','C']);options('sample',['First','Worst Return error','Largest gain over Scalar']);$('room').value='2'
function draw(){
 const j=+$('room').value,e=R[+$('item').value].examples[3*j+(+$('sample').value)]
 $('demo').textContent='Sound '+(e.t+1)+' ['+vec(e.sound)+']. Original readers used the same meter target. A dash means no original reader was tested.'
 $('pairs').innerHTML=table(['Method','Fresh forecast','Microphone','Squared error','Original forecast'],K.map((k,h)=>[k,F(e.pred[h]),F(e.truth),F(e.loss[h]),j<2&&h<3?F(e.live[h]):j<2&&h===4?F(e.full):'—']))
 $('inputs').innerHTML=table(['Input','Values'],[['Source sensors',vec(e.x)],['Room sensors',vec(e.z)],...e.codes.map((v,i)=>[K[i],vec(v)])])
 $('stats').innerHTML=table(['Method','Room A','Room B','Room C'],K.map((k,h)=>[k,...[0,1,2].map(t=>{const a=R.reduce((s,r)=>s+r.score[t][h],0)/R.length;return F(a)+(t===j?'<div style="height:7px;background:#11867e;width:'+a*110+'px"></div>':'')})]))
}
for(const id of ['item','sample','room'])$(id).onchange=draw
draw()
