const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Calibrated','Sensor','Feedback','Half','Direct','Equal'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),cells=['Rhythmic precise','Rhythmic noisy','Shuffled precise','Shuffled noisy']
options('item',R.map(r=>r.seed))
options('world',['Flight','Sound','Panel'])
options('sample',[...cells,'Largest calibration error'])
function draw(){
 const d=+$('world').value,r=R[+$('item').value],e=r.examples[d][+$('sample').value]
 $('demo').textContent='Tick '+e.t+' · '+cells[e.cell]+' · Feedback weight '+F(e.feedback)+' · Correct answer '+vec(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 1496 235" width="100%" role="img" aria-label="Feedback weight over time">'+r.log[d].map(([c,w],i)=>'<rect x="'+i+'" y="'+(230-220*w)+'" width="1.2" height="'+(220*w+3)+'" fill="'+['#84bba4','#14664b','#ebb281','#b95312'][c]+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Input','Value'],[['Sensors',vec(e.x)],['Command',vec(e.action)],['Receiver',vec(e.other)],['First',vec(e.readers[0])],['Second',vec(e.readers[1])],['Error history',vec(e.history)]])
 $('pairs').innerHTML=table(['Model','Second share','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,F(e.weights[j]),vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Test',...K],['Overall',...cells.map(x=>'First 32 · '+x),...cells.map(x=>'Last 96 · '+x)].map((label,i)=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.score[d][i][j],0)/R.length))]))
}
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
