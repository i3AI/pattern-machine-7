const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Greedy','Random','Fixed','Base','Flat','Full','Exact'],P=['']
for(let i=0;i<40;i++)for(let k=0;k<3;k++)P.push(P[i]+k)
const pct=x=>(100*x).toFixed(1)+'%',vec=x=>x.map(t=>t.toFixed(3)).join(', ')
options('run',R.map(r=>r.seed));options('method',K)
function draw(){
 const r=R[$('run').value],e=r.examples[$('trial').value],i=e.i,j=+$('method').value
 const answers=e.target[j].map((a,k)=>{const [p,t]=r.qs[j]?r.qs[j][k]:[0,k],b=e.output[j][k];return [P[p]||'Here',P[t+1],a?'Yes':'No',b?'Yes':'No',a===b?'✓':'Different']})
 const strip=x=>'<svg viewBox="0 0 400 12" width="100%">'+x.map((a,k)=>'<rect x="'+10*k+'" y="1" width="9" height="10" fill="'+(a?'#067568':'#d5dfe6')+'"><title>Question '+(k+1)+'</title></rect>').join('')+'</svg>'
 $('trace').innerHTML='<p>From room '+r.start[i]+' reach room <b>'+r.goal[i]+'</b>. Room numbers are for scoring. Dark squares show predicted returns for '+K[j]+'.</p>'+table(['Photo','Answers'],[['Goal A',strip(e.target[j])],['Chosen B',strip(e.output[j])]])+table(['Method','Presses','Actual room','Success in world'],K.map((k,m)=>[k,P[r.idx[i][m]]||'Stay',r.end[i][m],pct(r.score[m])]))+'<details open><summary>First follow the prefix, then test for a return to that point</summary>'+table(['Prefix','Test','Goal','Chosen','Match'],answers)+'</details><details><summary>Measured inputs and predictions rounded to three decimals</summary><p>B start '+vec(e.x)+'</p><p>A goal '+vec(e.y)+'</p>'+(j===6?'Exact uses the graph.':'<p>B prediction after route '+vec(e.forecast[j])+'</p><p>Actual destination without noise '+vec(e.actual[j])+'</p>')+'</details>'
}
$('run').onchange=()=>{const r=R[$('run').value];options('trial',r.examples.map(e=>e.i+' · Greedy '+(r.end[e.i][0]===r.goal[e.i]?'hit':'miss')));draw()}
$('method').onchange=$('trial').onchange=draw;$('run').onchange()
const avg=(k,j)=>R.reduce((a,r)=>a+r[k][j],0)/R.length
$('scores').innerHTML=table(['Method','Mean success','Mean distinct patterns on true graph'],K.map((k,j)=>[k,pct(avg('score',j)),avg('unique',j).toFixed(2)]))
