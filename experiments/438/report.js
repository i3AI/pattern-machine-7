const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Fast','Persist','Response','Correlation','Single','Fast + Response','Fast + Correlation','Fast + Single','Zero','Known rule'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', '),S=['Practice','Transfer','Random order','Recovery']
options('run',R.map(r=>r.seed));options('sample',R[0].examples.map(d=>'Block '+(d.t+1)))
options('axis',Array.from({length:8},(_,i)=>'Input '+(i+1)))
function draw(){
 const r=R[+$('run').value],d=r.examples[+$('sample').value],j=+$('axis').value,t=d.t
 $('trace').innerHTML='<p>Weight assigned to Response across 896 blocks. Taller bars give the upper forecast more influence. The selected block is red.</p><div style="display:flex;align-items:end;height:95px;background:#eee">'+r.log.map((a,i)=>'<span style="flex:1;min-width:'+(i===t?3:0)+'px;height:'+(a[13]*99+1)+'%;background:'+(i===t?'#c32':i>=640&&i<768?'#a56e22':'#176c61')+'"></span>').join('')+'</div><p>Gold marks the random interval. Block '+(t+1)+' uses weight '+F(r.log[t][13])+' averaged over channels.</p>'+
 table(['Upper model','Previous row with constant','Predicted row','Measured next row'],d.maps.map((m,i)=>[K[i+2],v(d.states[+(i===1)][j]),v(m[j]),v(d.truth[+(i===1)][j])]))+
 '<p>First reading to predict in this block. Previous sensor input with constant ['+v(d.x)+'].</p>'+
 table(['Model','Forecast','Actual reading'],[...d.forecasts,Array(8).fill(0),d.ideal].map((p,i)=>[K[i],v(p),v(d.target)]))
}
$('run').onchange=$('sample').onchange=$('axis').onchange=draw;draw()
$('scores').innerHTML=table(['Sensor error',...S],K.map((k,i)=>[k,...S.map((s,j)=>F(R.reduce((a,r)=>a+r.means[j][i],0)/R.length))]))
