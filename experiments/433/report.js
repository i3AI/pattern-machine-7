const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Early','Sensor','Known','Identity','Joint','Fast'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First new combination','Second block','Third block','Later combination','First familiar return','Last block']);options('type',K.slice(0,5));options('axis',[1,2,3,4,5,6,7,8])
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],k=+$('type').value,j=+$('axis').value,h=r.changes[e.version],w=(k===1?r.changes[0]:h).warm
 $('trace').innerHTML='<p>Coordinate learning example · rescaled input ['+v(w.x)+']. Fitted response ['+v(w.pred)+']. Actual ['+v(w.actual)+'].</p><p>Block '+e.t+' · first input with constant ['+v(e.x)+']</p>'+
 table(['Method','Forecast','Measured readings'],K.map((name,i)=>[name,v(e.pred[i]),v(e.target)]))+
 '<h4>Stored forecasts for this same input</h4>'+table(['Rule','Previous relative error','Axis weight','Joint weight','Prediction','Measured readings'],e.experts.map((p,i)=>[i+1,F(e.trace[k].loss[i][j]),F(e.trace[k].weights[i][j]),F(e.prior[i]),v(p),v(e.target)]))
}
for(const id of ['run','sample','type','axis'])$(id).onchange=draw
draw()
const avg=(i,key,j)=>R.reduce((s,r)=>s+r[key][j][i],0)/R.length
$('scores').innerHTML=table(['Method','First','Next two','Rest','Whole','Late returns'],K.map((name,i)=>[name,...[0,1,2,3].map(j=>F(avg(i,'score',j))),F(avg(i,'ret',2))]))+K.map((name,i)=>'<div>'+name+'<div style="height:9px;background:#197969;width:'+200*avg(i,'score',1)+'%"></div></div>').join('')
