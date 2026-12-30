const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Change','Sensor','Mixed','True','Joint','Fast'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First new combination','Second block','Third block','Later combination','First familiar return','Last block']);options('type',K.slice(0,5))
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],k=+$('type').value,b=e.parts[k][+$('bank').value],w=r.warm
 $('trace').innerHTML='<p>Last calibration block, first command including constant ['+v(w.x)+']. In-sample fit ['+v(w.pred)+']. Actual ['+v(w.actual)+'].</p><p>Test block '+e.t+' · first input ['+v(e.x)+']</p>'+
 table(['Method','Prediction on mixed wires','Measured response'],K.map((name,i)=>[name,v(e.pred[i]),v(e.target)]))+
 '<h4>'+K[k]+' · stored rules before update</h4>'+table(['Rule','Weight','Prediction','Target'],b.experts.map((p,i)=>[i+1,F(b.alpha[i]),v(p),v(b.target)]))+'<p>Bank forecast ['+v(b.prediction)+'].</p>'
 const avg=(i,key,j)=>R.reduce((s,r)=>s+r[key][j][i],0)/R.length
 $('scores').innerHTML=table(['True pair',1,2,3,4,5,6,7,8],Array.from({length:4},(_,i)=>[i+1,...r.loading[2*i].map((x,j)=>{let a=x*x+r.loading[2*i+1][j]**2;return '<span style="display:block;padding:6px;color:'+(a>.5?'white':'black')+';background:rgba(0,89,80,'+a+')">'+(100*a).toFixed(1)+'%</span>'})]))+
 '<p>Mean squared error over 20 runs. Lower is better.</p>'+table(['Method','First','Next two','Rest','Whole','Late returns'],K.map((name,i)=>[name,...[0,1,2,3].map(j=>F(avg(i,'score',j))),F(avg(i,'ret',2))]))
}
function reset(){options('bank',Array.from({length:+$('type').value===4?1:8},(_,i)=>i+1));draw()}
for(const id of ['run','sample','bank'])$(id).onchange=draw
$('type').onchange=reset;reset()
