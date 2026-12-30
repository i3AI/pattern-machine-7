const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Two','Fixed','Raw','One','Independent','Mean','Known','Zero','Broken'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', '),names=a=>a.map(i=>'ABC'[i]).join(' → ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last']);options('method',['Two','Raw'])
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],a=r[+$('method').value?'raw':'best']
 $('trace').innerHTML='<p>True visit order '+names(r.order)+'. Shorter bars mean lower error on the first two visits. The winning assignment is green.</p>'+a.map(([loss,ids],i)=>'<div>'+names(ids)+' · '+F(loss)+'<div style="height:9px;margin-bottom:7px;background:'+(i?'#b56840':'#176c61')+';width:'+loss/a[5][0]*95+'%"></div></div>').join('')+
 '<p>Third visit, forecast block '+e.i+'. Most recent reading ['+v(e.x)+']. Broken receives ['+v(e.bx)+'].</p>'+
 table(['Model','Next reading forecast','Observed next reading'],[...e.outputs,e.broken].map((p,i)=>[K[i],v(p),v(i===8?e.by:e.target)]))+
 '<details><summary>Fitted slopes from the preceding block</summary>'+table(['Input','Predicted effect on each output'],e.s.map((s,i)=>[i+1,v(s)]))+'</details>'
}
$('run').onchange=$('sample').onchange=$('method').onchange=draw;draw()
$('scores').innerHTML=table(['Model','First forecast','Last eight'],K.map((name,i)=>[name,...[r=>r.log[0][i],r=>r.log.slice(-8).reduce((a,b)=>a+b[i],0)/8].map(fn=>F(R.reduce((a,r)=>a+fn(r),0)/R.length))]))
