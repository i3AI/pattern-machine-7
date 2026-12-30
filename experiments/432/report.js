const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Early','Sensor','Known','Joint','Fast','Physical'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First new combination','Second block','Third block','Later combination','First familiar return','Last block']);options('type',K.slice(0,5))
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],k=+$('type').value,b=e.parts[k][+$('bank').value],h=r.changes[e.version],w=(k===1?r.changes[0]:h).warm
 $('trace').innerHTML='<p>Last fitted block in rescaled coordinates · input ['+v(w.x)+']. Fit ['+v(w.pred)+']. Actual ['+v(w.actual)+'].</p><p>Block '+e.t+' · previous readings with constant ['+v(e.x)+']</p>'+
 table(['Method','Prediction','Actual'],K.map((name,i)=>[name,v(e.pred[i]),v(e.target)]))+
 '<h4>'+K[k]+' · stored rules before update</h4>'+table(['Rule','Weight','Prediction','Target'],b.experts.map((p,i)=>[i+1,F(b.alpha[i]),v(p),v(b.target)]))+'<p>Combined forecast ['+v(b.prediction)+'].</p>'
 const avg=(i,key,j)=>R.reduce((s,r)=>s+r[key][j][i],0)/R.length
 $('scores').innerHTML=table(['Method','First','Next two','Rest','Whole','Late returns'],K.map((name,i)=>[name,...[0,1,2,3].map(j=>F(avg(i,'score',j))),F(avg(i,'ret',2))]))+'<p>Next two blocks · mean squared error</p>'+K.map((name,i)=>'<div>'+name+'<div style="height:9px;background:#197969;width:'+100*avg(i,'score',1)+'%"></div></div>').join('')
}
function reset(){options('bank',Array.from({length:+$('type').value===4?1:8},(_,i)=>i+1));draw()}
for(const id of ['run','sample','bank'])$(id).onchange=draw
$('type').onchange=reset;reset()
