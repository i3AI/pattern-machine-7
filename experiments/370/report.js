const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Recruit','Closed','Recent','Named'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('world',['Flight','Sound','Panel'])
options('twin',['New question','Extra noise'])
options('sample',['First encounter','End of first visit','Return','Return trial 65','End of return','Largest Recruit error on return'])
function draw(){
 const d=+$('world').value,h=+$('twin').value,r=R[+$('item').value],e=r.examples[d][h][+$('sample').value],c=r.checks[d][h]
 $('demo').textContent='Trial '+(e.i+1)+' in this world. Readers added after these answer counts — '+(c.filter(x=>x[4]).map(x=>x[0]).join(', ')||'none')+'.'
 $('strip').innerHTML='<svg viewBox="0 0 1560 55" width="100%" role="img" aria-label="Reader choices across six visits">'+r.chosen[d][h].map((v,i)=>'<rect x="'+(i+4*Math.floor(i/256))+'" width="1.1" height="45" fill="'+['#206297','#d89721','#198361','#874e99'][v]+'"/>').join('')+'</svg>'
 $('inputs').textContent='Sensors '+vec(e.x)+' · Command '+vec(e.action)+' · Receiver '+vec(e.other)+' · Unused inputs are zero.'
 $('pairs').innerHTML=table(['Model','Predicted','Correct answer','Squared error'],K.map((k,j)=>[k,vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('checks').innerHTML=table(['Answers','Mean gain','Required gain','Saved'],c.map(([n,j,g,t,b])=>[n,F(g),F(t),b?'Yes':'No']))
 $('stats').innerHTML=table(['Visit and trials',...K],[[2,2,'First · 129–256'],[4,0,'Return · 1–8'],[4,1,'Return · 33–64'],[4,2,'Return · 129–256']].map(([v,p,label])=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.score[d][h][v][p][j],0)/R.length))]))
}
for(const id of ['item','world','twin','sample'])$(id).onchange=draw
draw()
