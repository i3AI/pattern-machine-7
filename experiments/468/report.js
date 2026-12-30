const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Local','One','Broken','Window','Told'],S=['A','B','C','Unrelated'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed))
function draw(){
 const r=R[$('run').value],j=+$('visit').value,k=+$('pair').value,start=r.durations.slice(0,j+1).reduce((a,b)=>a+b,0),i=start+k
 const strip=m=>'<div style="display:flex;height:40px;background:#e3ece9;align-items:end">'+r.trace.slice(start,start+r.durations[j+1]).map((a,n)=>'<span title="Reading '+(n+1)+' · '+(100*a[m][0]).toFixed(4)+'%" style="flex:1;height:'+Math.max(2,100*a[m][0])+'%;background:'+(n===k?'#c65623':'#126c62')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Measured probability assigned to a change after each reading. Full height means 100%. Orange marks the selected reading. Read these probabilities after the predictions below.</p>'+table(['Model','Change probability','Selected'],K.slice(0,4).map((v,m)=>[v,strip(m),(100*r.trace[i][m][0]).toFixed(4)+'%']))+'<p>Input '+vec(r.x[i])+'</p>'+table(['Before observing',1,2,3,4,5,6,7,8],[...K.map((v,m)=>[v,...r.pred[i][m].map(F)]),['Actual',...r.y[i].map(F)]])
}
$('visit').onchange=()=>{const r=R[$('run').value];options('pair',Array.from({length:r.durations[1+(+$('visit').value)]},(_,i)=>i+1));draw()}
$('run').onchange=()=>{options('visit',R[$('run').value].order.map((x,i)=>(i+1)+' · '+S[x]));$('visit').onchange()}
$('pair').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Window',...K],['Warmup','All','First','Familiar 2–8','Unrelated 2–8','Stable'].map((v,i)=>[v,...K.map((_,j)=>F(R.reduce((s,r)=>s+r.means[i][j],0)/R.length))]))
