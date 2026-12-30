const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Split','Pooled','Center','Known','Sensor','Feedback'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),cells=['Rhythmic precise','Rhythmic noisy','Shuffled precise','Shuffled noisy']
options('item',R.map(r=>r.seed))
options('world',['Flight','Sound','Panel'])
options('twin',['Independent','Shared'])
options('sample',[...cells,'Largest Split error'])
function draw(){
 const d=+$('world').value,h=+$('twin').value,r=R[+$('item').value],e=r.examples[d][h][+$('sample').value]
 $('demo').textContent='Tick '+e.t+' · '+cells[e.cell]+' · Judged '+(e.inferred?'noisy':'precise')+' · Four readings '+vec(e.taps)
 $('chart').innerHTML='<svg viewBox="0 0 1496 70" width="100%" role="img" aria-label="Noise classification"><g>'+r.log[d][h].map(([c,w],i)=>'<rect x="'+i+'" width="1.2" height="60" fill="'+(c%2===w?'#14664b':'#b95312')+'"/>').join('')+'</g></svg>'
 $('inputs').innerHTML=table(['Input','Value'],[['Sensors',vec(e.x)],['Command',vec(e.action)],['Receiver',vec(e.other)],['First',vec(e.readers[0])],['Second',vec(e.readers[1])],['Error history',vec(e.history)]])
 $('pairs').innerHTML=table(['Model','Second share','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,F(e.weights[j]),vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Errors',...K],['Independent','Shared'].map((label,i)=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.score[d][i][j],0)/R.length))]))
}
for(const id of ['item','world','twin','sample'])$(id).onchange=draw
draw()
