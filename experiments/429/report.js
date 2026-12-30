const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Growing','NoGrowth','Hard','Recent','Cumulative','Known','Fast'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>(r.stationary?'Stationary ':'Switching ')+r.kind+' '+r.seed))
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],l=r.log[e.t],a=R.filter(x=>x.kind===r.kind&&x.stationary===r.stationary)
 $('trace').innerHTML='<p>Memory count after each block. Orange marks a new memory.</p><div style="display:flex;height:60px;align-items:end">'+r.log.map((b,i)=>'<span title="Block '+i+', count '+b[2]+'" style="flex:1;background:'+(b[4]?'#c25421':'#166d62')+';height:'+b[2]*10+'px"></span>').join('')+'</div>'+
 '<p>Block '+e.t+', first input with constant ['+v(e.x)+']. '+(l[4]?'Added a rule. Validation margins were '+v(l.slice(5,7))+' and the four conditions in order were '+r.log.slice(e.t-3,e.t+1).map(b=>b[1]).join(', ')+'.':'No addition.')+'</p>'+
 table(['Rule','Previous normalized error','Weight','Prediction','Actual'],e.experts.map((p,i)=>[i+1,F(e.old[i]),F(e.alpha[i]),v(p),v(e.target)]))+
 table(['Method','Prediction','Actual'],K.map((k,i)=>[k,v(e.pred[i]),v(e.target)]))
 $('scores').innerHTML='<p>'+r.kind+' · '+(r.stationary?'stationary control, matched time intervals':'switching, return visits')+'</p>'+table(['Method','First','Early','Late','Whole'],K.map((k,i)=>[k,...[3,0,1,2].map(j=>F(a.reduce((s,b)=>s+b.score[j][i],0)/a.length))]))
}
function reset(){let r=R[+$('run').value];options('sample',r.examples.map(e=>e.t+(r.log[e.t][4]?' · addition':'')));draw()}
$('run').onchange=reset;$('sample').onchange=draw;reset()
