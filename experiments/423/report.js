const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Partner','Swapped','Shuffle','Common','Broadcast','Blind'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','2049th','Last','Largest Partner error']);options('device',['A','B'])
function bank(e){return table(['Sensor','Input','Prediction','Actual'],e.x.map((x,i)=>[i+1,v(x),v(e.local[i]),v(e.y[i])]))+'<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+'].</p>'}
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=+$('device').value
 $('trace').innerHTML='<h4>Last display group 8191 · '+ 'AB'[j]+'</h4>'+bank(r.motion[j])+'<p>Probe coordinates ['+v(r.pair)+']. These are in-sample fits. Shuffle uses the permuted target.</p>'+
 table(['Pairing','Learned direction','Predicted pair','Target pair'],r.links[j].map((a,i)=>[i?'Shuffle':'Partner',v(a.direction),v(a.pred),v(a.target)]))+
 '<h4>Test group '+e.t+' · first of eight probes</h4>'+bank(e.probe)+'<p>Probe coordinates ['+v(e.private)+'].</p>'+
 table(['Reader','Command followed by products','Prediction','Actual'],K.map((k,i)=>[k,v(e.inputs[j][i]),F(e.pred[i][j]),F(e.target[j])]))
}
for(const id of ['run','sample','device'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','A','B','Combined error'],K.map((k,i)=>{let [a,b]=[0,1].map(j=>R.reduce((s,r)=>s+r.score[i][j],0)/R.length);return [k,F(a),F(b),'<div style="background:#399b92;height:12px;width:'+100*(a+b)+'%"></div>'+F(a+b)]}))
