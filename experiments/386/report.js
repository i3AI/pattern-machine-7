const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Aligned','Ordered','Frozen','Full','Blind'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>e.b+' · '+['first','worst A','worst B'][i%3]))
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
options('task',['A · Dial','B · Background'])
function draw(){
 const r=R[+$('item').value],j=+$('unit').value,d=+$('task').value,e=r.examples[+$('sample').value],m=Math.max(...r.log.flatMap(t=>t.score[d].slice(0,3)))
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Push '+e.x[0][1]+' · Next value '+F(e.truth[d])+' · Chart maximum '+F(m)
 $('chart').innerHTML='<svg viewBox="0 0 576 160" width="100%" role="img" aria-label="Squared prediction error"><rect x="192" width="96" height="160" fill="#ddd"/>'+['#13775b','#cd6018','#285989'].map((c,k)=>'<polyline fill="none" stroke="'+c+'" stroke-width="1.9" points="'+r.log.map((t,i)=>6*i+','+(155-150*t.score[d][k]/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Probe','Live prediction','Frozen prediction','Reading'],e.cmd[j].map((x,i)=>[vec(x),F(e.forecast[j][i]),F(e.forecastFixed[j][i]),F(e.obs[j][i])]))+table(['Upper layer','Source inputs','Prediction','Receiver target'],[['Live',vec(e.local.slice(0,4)),vec(e.upper),vec(e.local.slice(4))],['Frozen',vec(e.fixed.slice(0,4)),vec(e.upperFixed),vec(e.fixed.slice(4))]])
 $('pairs').innerHTML=table(['Reader','Prediction','Target','Squared error','Input including constant and push'],K.map((k,i)=>[k,F(e.pred[d][i]),F(e.truth[d]),F(e.loss[d][i]),vec(e.x[i])]))
 $('stats').innerHTML=table(['Model','Early A','Late A','Late B'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,a)=>s+(j?a.late[j-1][i]:a.early[i]),0)/R.length))]))
}
for(const id of ['item','unit','sample','task'])$(id).onchange=draw
draw()
