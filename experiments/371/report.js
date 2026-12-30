const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Feedback','Persist','Trend','Equal','Direct','Supplied'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('world',['Flight','Sound','Panel'])
options('twin',['Rhythmic','Shuffled'])
options('sample',['40','90','190','540','Largest feedback error'])
function draw(){
 const d=+$('world').value,h=+$('twin').value,r=R[+$('item').value],e=r.examples[d][h][+$('sample').value]
 $('demo').textContent='Tick '+e.t+' · Observed answers through tick '+(e.t-9)+' · Correct target '+vec(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 480 118" width="100%" role="img" aria-label="Past relative errors"><path d="M0 59H480" stroke="#889"/>'+e.history.map((x,i)=>'<rect x="'+(i*60+5)+'" y="'+(59-54*Math.max(0,x))+'" width="49" height="'+54*Math.abs(x)+'" fill="'+(x>0?'#198361':'#c87026')+'"><title>'+F(x)+'</title></rect>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Input','Value'],[['Sensors',vec(e.x)],['Command',vec(e.action)],['Receiver',vec(e.other)],['First',vec(e.readers[0])],['Second',vec(e.readers[1])],['Error history',vec(e.history)]])
 $('pairs').innerHTML=table(['Model','Second share','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,F(e.weights[j]),vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Test',...K],['Rhythmic','Shuffled'].map((label,i)=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.score[d][i][j],0)/R.length))]))
}
for(const id of ['item','world','twin','sample'])$(id).onchange=draw
draw()
