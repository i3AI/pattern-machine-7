const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Product','Means','Random','Known','Cumulative','Recent'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.kind+' '+r.seed));options('sample',['First return','Next block','Second return + 2','Sixth return','Last block'])
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],l=r.log[e.t],a=R.filter(x=>x.kind===r.kind)
 const strip=(j)=>'<div style="display:flex">'+r.log.map((b,i)=>'<span title="Block '+i+' value '+b[j]+'" style="height:17px;flex:1;background:'+(b[j]?'#ba582b':'#17655d')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>True condition · green 0 and orange 1</p>'+strip(1)+'<p>Product prediction slot · colors may be reversed</p>'+strip(2)+'<p>Block '+e.t+' · first observation including constant ['+v(e.x)+']</p>'+
 table(['Method','Forecast slot','Update slot','Prediction','Actual'],K.map((k,i)=>[k,i<3?l[2+i]:i===3?l[1]:'single',i<3?l[5+i]:i===3?l[1]:'single',v(e.pred[i]),v(e.target)]))+
 '<details><summary>Product assignment after the block</summary><p>Average products ['+v(e.signal)+']. Squared distances ['+v(e.dist)+']. Update slot '+l[5]+'.</p></details>'
 $('scores').innerHTML=table(['Method','First','Early','Late','Whole','Passes'],K.map((k,i)=>[k,...[3,0,1,2].map(j=>F(a.reduce((s,b)=>s+b.score[j][i],0)/a.length)),a.filter(b=>b.gates[i]).length+'/20']))
}
for(const id of ['run','sample'])$(id).onchange=draw
draw()
