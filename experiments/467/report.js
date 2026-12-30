const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Local','Broken','Window','Told'],S=['A','B','C','Unrelated'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed))
function draw(){
 const r=R[$('run').value],j=+$('visit').value,k=+$('pair').value,start=r.durations.slice(0,j+1).reduce((a,b)=>a+b,0),i=start+k
 const strip=m=>'<div style="display:flex;height:29px">'+r.alarms.slice(start,start+r.durations[j+1]).map((a,n)=>'<span title="Reading '+(n+1)+(a[m]?' alarm':' quiet')+'" style="flex:1;background:'+(a[m]?'#c65623':'#d2e8e3')+';border-bottom:'+(k===n?'6px solid #152937':'none')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Each stripe is a reading after the real change. Orange means an alarm after observing it. Black marks the selected reading.</p>'+table(['Reader','Recorded alarms'],K.map((v,m)=>[v,strip(m)]))+'<p>Input '+vec(r.x[i])+'</p>'+table(['Forecast',1,2,3,4,5,6,7,8],[...K.map((v,m)=>[v,...r.pred[i][m].map(F)]),['Actual',...r.y[i].map(F)]])+'<p>Before this reading Joint used '+(r.trace[i][0]<0?'the local fit.':'proposal '+r.trace[i][0]+' with weight '+F(r.trace[i][1])+'. Zero denotes the empty proposal.')+'</p>'
}
$('visit').onchange=()=>{const r=R[$('run').value];options('pair',Array.from({length:r.durations[1+(+$('visit').value)]},(_,i)=>i+1));draw()}
$('run').onchange=()=>{options('visit',R[$('run').value].order.map((x,i)=>(i+1)+' · '+S[x]));$('visit').onchange()}
$('pair').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Window',...K],['Warmup','All','First','Familiar 2–8','Unrelated 2–8','Stable'].map((v,i)=>[v,...K.map((_,j)=>F(R.reduce((s,r)=>s+r.means[i][j],0)/R.length))]))
