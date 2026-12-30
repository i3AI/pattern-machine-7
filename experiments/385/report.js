const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Action','Scrambled','Persistent','Bank','History','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',['First','101','501','1501','Largest regret for Action'])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],j=+$('unit').value,limit=Math.max(1,...e.outcomes.map(Math.abs)),pos=x=>300+222*x/limit
 $('demo').textContent='Group '+e.k+' · Dial '+F(e.theta)+' · Background '+F(e.eta)+' · Goal '+F(e.goal)+' · Actual positions for −1 and +1 are '+vec(e.outcomes)
 $('chart').innerHTML='<svg viewBox="0 0 600 100" width="100%" role="img" aria-label="Goal and potential outcomes"><path d="M60 50H540" stroke="#888"/><path d="M'+pos(e.goal)+' 8v84" stroke="#16845a" stroke-width="3"/>'+e.outcomes.map((v,i)=>'<circle cx="'+pos(v)+'" cy="50" r="6" fill="#215b97"/><text text-anchor="middle" x="'+pos(v)+'" y="'+(i?85:28)+'">'+(i?'+1':'−1')+'</text>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Command','Prediction','Reading'],e.probes[j].map(a=>[vec(a.slice(0,4)),F(a[5]),F(a[4])]))+table(['Upper input','Prediction','Target'],[[vec(e.upper.x),vec(e.upper.pred),vec(e.upper.target)]])
 $('pairs').innerHTML=table(['Model','Forecast −1','Forecast +1','Choice','Actual result','Regret','Message'],K.map((k,i)=>[k,...e.pred[i].map(F),e.choice[i],F(e.outcomes[(1+e.choice[i])/2]),F(e.regret[i]),vec(e.codes[i])]))
 $('stats').innerHTML=table(['Model','Regret','Goal error','Forecast error'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,a)=>s+a.score[j][i],0)/R.length))]))
}
for(const id of ['item','unit','sample'])$(id).onchange=draw
draw()
