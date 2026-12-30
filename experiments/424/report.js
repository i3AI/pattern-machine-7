const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,N=['Sparse','Random','Dense','Roles'],K=[...N,...N.map(x=>x+' broadcast'),'Blind'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','2049th','Last','Largest Sparse error']);options('device',['A','B']);options('wire',N)
function bank(e,upper){return table(['Sensor','Input','Prediction','Actual'],e.x.map((x,i)=>[i+1,v(x),v(e.local[i]),v(e.y[i])]))+(upper?'<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+'].</p>':'')}
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=+$('device').value,k=+$('wire').value,a=r.links[j][k],ids=r.ids[k]||[]
 let grid=table(['Wire',1,2,3,4,5,6,7,8],r.order.map((_,u)=>[u+1,...r.order.map((_,w)=>{let p=r.pairs.findIndex(([x,y])=>x===u&&y===w);return p<0?'':ids.includes(p)?(r.cross[p]?'<b style="color:#198363">●</b>':'×'):'·'})]))
 $('trace').innerHTML=(k===3?'<p>Known roles use all 16 driver–follower combinations.</p>':'<p>Shuffled wires · ● connects different roles, × connects the same role, · omitted. Roles are revealed only for this audit.</p>'+grid)+
 '<h4>Display '+ 'AB'[j]+' · last paired group</h4>'+bank(r.motion[j],true)+'<p>'+N[k]+' probe coordinates ['+v(a.input)+'] predicted ['+v(a.pred)+'] during training. Observed ['+v(r.targets[j])+'].</p>'+
 '<h4>Group '+e.t+' · first probe in original order</h4>'+bank(e.probe,k===3)+
 (k===3?'':'<p>Signals after shuffling ['+v(r.order.map(i=>e.probe.z[i]))+'].</p>')+'<p>Eight-group input averages ['+v(k===3?e.avg[1]:ids.map(i=>e.avg[0][i]))+'] → ['+v(e.private[k])+'].</p>'+
 table(['Reader','Command followed by products','Prediction','Actual'],K.map((name,i)=>[name,v(e.inputs[j][i]),F(e.pred[i][j]),F(e.target[j])]))
}
for(const id of ['run','sample','device','wire'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','A','B','Combined error','Passes'],K.map((k,i)=>{let [a,b]=[0,1].map(j=>R.reduce((s,r)=>s+r.score[i][j],0)/R.length);return [k,F(a),F(b),'<div style="background:#399b92;height:12px;width:'+60*(a+b)+'%"></div>'+F(a+b),R.filter(r=>r.gates[i]).length+'/20']}))
