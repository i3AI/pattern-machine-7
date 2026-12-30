const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Keep','Expand','Fresh','Recent'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],j=+$('visit').value,e=r.examples[3*j+(+$('sample').value)],a=e.models[0],l=r.log.filter(row=>row[0]===j)
 const count=(k)=>'<div style="height:47px;display:flex;align-items:end">'+r.log.map((row,i)=>'<span title="Block '+i+' · '+row[k]+' rules" style="flex:1;height:'+row[k]/56*100+'%;background:'+(row[k]>28?'#ae481a':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Keep and Expand started with '+r.entry+' rules. Each bar gives the number stored after one block. Orange means more than 28.</p><p>Keep</p>'+count(6)+'<p>Expand</p>'+count(10)+
 '<p>Visit '+(j+1)+' · block '+(e.t+1)+' · first input including constant ['+v(a.x)+'].</p>'+
 table(['Model','Rules before','Forecast','Measured reading'],K.map((name,i)=>[name,i===3?'last two blocks':e.models[i].count,v(i===3?a.recent:e.models[i].pred),v(a.target)]))+
 table(['Model','First','Early','Late'],K.map((name,i)=>[name,...['first','early','late'].map(k=>F(r[k][j][i===3?0:i][i===3?2:0]))]))
}
function reset(){const r=R[+$('run').value];options('visit',Array.from({length:20},(_,i)=>{let k=r.examples[3*i].kind;return (i+1)+' · '+(k===8?'motion':k===9?'code':(i<10?'new ':'return ')+String.fromCharCode(65+k))}));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
const sets=[['New · late','late',0,8],['Return · early','early',10,18],['Return · late','late',10,18],['Motion · final','late',18,19],['Code · final','late',19,20]]
$('scores').innerHTML=table(['Across runs',...K],sets.map(([name,key,start,end])=>[name,...K.map((_,i)=>F(R.reduce((s,r)=>s+r[key].slice(start,end).reduce((u,b)=>u+b[i===3?0:i][i===3?2:0],0),0)/R.length/(end-start)))]))
