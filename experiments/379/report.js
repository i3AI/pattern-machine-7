const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Grow','Open','One','Scheduled','Live'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('world',['Changed','Unchanged'])
options('motor',['A','B'])
options('sample',R[0].rows[0].examples.map((e,i)=>e.b+(i%2?' · worst A':' · first')))
function draw(){
 const r=R[+$('item').value].rows[+$('world').value],d=+$('motor').value,e=r.examples[+$('sample').value],m=Math.max(...r.log.flatMap(t=>[t.score[d][0],t.score[d][2]]))
 $('demo').textContent='Batch '+e.b+' · Trial '+e.k+' · Motor command '+F(e.cmd)+' · Correct response '+F(e.truth[d])+' · Chart maximum '+F(m)
 $('chart').innerHTML='<svg viewBox="0 0 704 180" width="100%" role="img" aria-label="Changing motor error"><rect x="192" width="128" height="180" fill="#ddd"/>'+[0,2].map(j=>'<polyline fill="none" stroke="'+(j?'#c45a16':'#14664b')+'" stroke-width="1.7" points="'+r.log.map((t,i)=>2*i+','+(178-174*t.score[d][j]/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Device command','Prediction','Observation'],[[vec(e.x),F(e.base),F(e.result)]])+table(['Direction 1','Direction 2','Error'],e.design.map((a,i)=>[...a.map(F),F(e.residual[i])]))
 $('inputs').innerHTML+=table(['Batch','Gain','Threshold'],r.checks.map(([i,g,t])=>[i,F(g),F(t)]))
 $('pairs').innerHTML=table(['Model','Prediction','Target','Squared error','Message'],K.map((k,j)=>[k,F(e.pred[d][j]),F(e.truth[d]),F(e.loss[d][j]),vec(e.codes[j])]))
 $('stats').innerHTML=table(['Motor and batches',...K],['A · 96–127','A · 320–383','B · 320–383'].map((label,i)=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.rows[+$('world').value].score[i][j],0)/R.length))]))
}
for(const id of ['item','world','motor','sample'])$(id).onchange=draw
draw()
