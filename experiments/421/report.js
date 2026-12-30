const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Address','Shared','Locked','Replace','Shuffled','Broadcast','Raw','Blind'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','513th','Last','Largest combined Address error']);options('device',['A','B'])
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=+$('device').value,d=r.demo[j]
 $('trace').innerHTML='<p>Group '+e.t+' · first probe of eight</p>'+table(['Sensor','Probe','Forecast','Reading'],e.x.map((x,i)=>[i+1,v(x),F(e.local[i][0]),F(e.y[i][0])]))+
 '<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+']. Current two numbers ['+v(e.private)+'].</p><p>Earlier training at group '+d.t+' used ['+v(d.h)+']. Command '+F(d.command)+' × response '+F(d.outcome)+' gave feedback '+F(d.feedback)+'. The complete feedback block gave direction ['+v(d.direction)+'].</p>'+
 table(['Reader','Command followed by products','Prediction','Actual'],K.map((k,i)=>[k,v(e.inputs[j][i]),F(e.pred[i][j]),F(e.target[j])]))
}
for(const id of ['run','sample','device'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','A','B','Combined error','Passes'],K.map((k,i)=>{let [a,b]=[0,1].map(j=>R.reduce((s,r)=>s+r.score[i][j],0)/R.length);return [k,F(a),F(b),'<div style="background:#399b92;height:12px;width:'+60*(a+b)+'%"></div>'+F(a+b),R.filter(r=>i?r.gates[i]:r.passes).length+'/20']}))
