const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,N=['Discover','Random','Flat','Known'],K=[...N,'Blind'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','2049th','Last','Largest Discover error']);options('device',['A','B','C','D']);options('wire',N)
function bank(e,upper){return table(['Sensor','Input','Prediction','Actual'],e.x.map((x,i)=>[i+1,v(x),v(e.local[i]),v(e.y[i])]))+(upper?'<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+'].</p>':'')}
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=+$('device').value,k=+$('wire').value,p=r.picks[j][k],a=r.links[j][k],ids=r.projections[k][p][0]
 const wires=r.projections[k].map((_,g)=>'<p>Set '+(g+1)+(p===g?' · selected':'')+'</p>'+r.labels[k].map((b,i)=>b===g?'<span style="display:inline-block;color:white;margin:2px;padding:6px;background:'+(r.labels[3][i]?'#90553a':'#21665e')+'">'+(i+1)+'</span>':'').join('')).join('')
 $('trace').innerHTML='<p>Observed wire numbers, colored by true machine for inspection only. Green is machine 1 (A, B), brown is machine 2 (C, D).</p>'+wires+
 '<h4>Display '+ 'ABCD'[j]+' · last validation group</h4>'+bank(r.motion[j],true)+
 table(['Set','Input','Predicted pair','Actual','Validation error'],a.map((x,i)=>[i+1,v(x.input),v(x.pred),v(r.targets[j]),F(x.loss)]))+
 '<h4>Test group '+e.t+' · first probes, original machine order</h4>'+e.probes.map((b,i)=>'<p>Machine '+(i+1)+'</p>'+bank(b,false)).join('')+
 '<p>Selected pair products averaged over eight groups ['+v(ids.map(i=>e.avg[i]))+'].</p>'+
 table(['Reader','Command and product','Prediction','Actual'],K.map((name,i)=>[name,v(e.inputs[j][i]),F(e.pred[i][j]),F(e.target[j])]))
}
for(const id of ['run','sample','device','wire'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','A','B','C','D','Passes'],K.map((name,i)=>[name,...[0,1,2,3].map(j=>F(R.reduce((s,r)=>s+r.score[i][j],0)/R.length)),R.filter(r=>r.gates[i]).length+'/20']))
