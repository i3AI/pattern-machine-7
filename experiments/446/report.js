const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Local','Prior','Fixed','Stale','Revise','Direct','Uniform','Zero'],S=['First','Second','Last'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',Array.from({length:9},(_,i)=>i+4));options('block',S);options('size',[2,16])
function draw(){
 const e=R[+$('run').value].examples[6*+$('visit').value+2*+$('block').value+(+$('size').value)]
 const bar=w=>'<div style="min-width:120px;background:#eee"><div style="height:9px;width:'+100*w+'%;background:#176c61"></div></div>'+F(w)
 $('trace').innerHTML='<p>Visit '+(e.visit+1)+', block '+(e.block+1)+'. The active rule was '+['Linear','Forward','Reverse'][e.kind]+'. The learner did not receive this name.</p>'+
 table(['Alternative','Prior weight','Revised weight','Uniform start after evidence'],e.prior.map((p,i)=>[i?'Slot '+i:'Recent',bar(p),bar(e.post[i]),bar(e.flat[i])]))+
 '<details><summary>Show '+e.size+' observed pairs</summary>'+table(['Previous reading','Next reading'],e.seen.map((s,i)=>[v(e.observations[i]),v(s)]))+'</details>'+
 '<p>First withheld query input ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Model','Predicted next reading'],e.pred.map((p,i)=>[K[i],v(p)]))+
 '<details><summary>Individual upper forecasts</summary>'+table(['Source','Prediction'],e.components.map((p,i)=>[i?'Slot '+i:'Recent',v(p)]))+'</details>'
}
for(const id of ['run','visit','block','size'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Model',...S.flatMap(s=>[s+' · 2',s+' · 16'])],K.map((name,i)=>[name,...Array.from({length:6},(_,k)=>F(R.reduce((s,r)=>s+r.scores[Math.floor(k/2)][k%2][i],0)/R.length))]))
