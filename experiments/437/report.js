const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Keep','Expand','Fresh','Oldest','Pool','Recent'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],j=+$('visit').value,e=r.examples[3*j+(+$('sample').value)],a=e.models[0],l=r.log.filter(row=>row[0]===j)
 const events=k=>'<div style="height:40px;display:flex;align-items:end;background:#eee">'+r.log.map((row,i)=>'<span title="Block '+(i+1)+'" style="flex:1;height:'+(r.events[k].some(t=>t[0]===i+1)?100:4)+'%;background:'+(row[0]===j?'#b34920':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Each tall mark shows a removal over the whole stream. Orange marks the selected visit. The bank started with '+r.entry+' rules.</p><p>Oldest · '+r.events[0].length+' removals</p>'+events(0)+'<p>Pool · '+r.events[1].length+' combinations</p>'+events(1)+
 '<p>Visit '+(j+1)+' · block '+(e.t+1)+' · first input including constant ['+v(a.x)+'].</p>'+
 table(['Model','Rules before','Forecast','Measured reading'],K.map((name,i)=>[name,i===5?'last two blocks':e.models[i].count,v(i===5?a.recent:e.models[i].pred),v(a.target)]))+
 table(['Model','First','Early','Late'],K.map((name,i)=>[name,...['first','early','late'].map(k=>F(r[k][j][i===5?0:i][i===5?2:0]))]))
}
function reset(){const r=R[+$('run').value];options('visit',Array.from({length:20},(_,i)=>{let k=r.examples[3*i].kind;return (i+1)+' · '+(k===8?'motion':k===9?'code':(i<10?'new ':'return ')+String.fromCharCode(65+k))}));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
const sets=[['New · late','late',0,8],['Return · early','early',10,18],['Return · late','late',10,18],['Motion · early','early',18,19],['Code · early','early',19,20],['Motion · final','late',18,19],['Code · final','late',19,20]]
$('scores').innerHTML=table(['Across runs',...K],sets.map(([name,key,start,end])=>[name,...K.map((_,i)=>F(R.reduce((s,r)=>s+r[key].slice(start,end).reduce((u,b)=>u+b[i===5?0:i][i===5?2:0],0),0)/R.length/(end-start)))]))
