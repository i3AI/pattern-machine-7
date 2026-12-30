const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Feedback','Shuffle','Blind','Cross','Random','Full','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('split',['Ordinary','Shifted']);options('task',['Movement','Energy']);options('sample',['First','Worst Feedback movement','Worst Feedback energy'])
function draw(){
 const j=+$('split').value,h=+$('task').value,r=R[+$('item').value],e=r.examples[3*j+(+$('sample').value)]
 $('demo').textContent='Encounter '+(e.t+1)+'. Sensors ['+vec(e.x)+']. Forces ['+vec(e.force)+'].'
 $('pairs').innerHTML=table(['Model','Code','Forecast','Meter','Squared error'],K.map((k,i)=>[k,vec(e.codes[i]),F(e.pred[i][h]),F(e.truth[h]),F(e.loss[i][h])]))
 $('teach').textContent='Practice encounter 16353. Sensors ['+vec(r.teacherInput[0])+']. Forces ['+vec(r.teacherInput[1])+']. Blind receives no force.'
 $('teachers').innerHTML=table(['Reader','Practice code','Practice forecast','Practice meter','Test forecast','Test meter'],r.teaching.map(([a,b],i)=>[K[i],vec(a),F(b),F(r.teacherInput[2]),F(e.teacher[i]),F(e.truth[0])]))
 $('stats').innerHTML=table(['Model','Ordinary','Shifted'],K.map((k,i)=>[k,...[0,1].map(t=>{const a=R.reduce((s,u)=>s+u.score[t][i][h],0)/R.length;return F(a)+(j===t?'<div style="height:7px;background:#11867e;width:'+a*(h?4000:800)+'px"></div>':'')})]))
}
for(const id of ['item','sample','split','task'])$(id).onchange=draw
draw()
