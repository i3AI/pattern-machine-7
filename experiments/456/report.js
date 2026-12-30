const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Return','One','Frequency','Scrambled','Raw','Separate','Count','Ideal'],P=['']
for(let i=0;i<40;i++)for(let k=0;k<3;k++)P.push(P[i]+k)
const pct=x=>(100*x).toFixed(1)+'%',vec=x=>x.map(t=>t.toFixed(3)).join(', ')
options('run',R.map(r=>r.seed))
function draw(){
 const r=R[$('run').value],e=r.examples[$('trial').value],i=e.i
 const strip=x=>'<svg viewBox="0 0 404 14" width="100%">'+x.map((v,j)=>'<rect x="'+(10*j+(j>=3?6:0)+(j>=12?6:0))+'" y="2" width="9" height="10" fill="'+(v?'#067568':'#d5dfe6')+'"><title>'+P[j+1]+' '+(v?'yes':'no')+'</title></rect>').join('')+'</svg>'
 $('trace').innerHTML='<p>Start in room '+r.start[i]+'. Reach room <b>'+r.goal[i]+'</b>. Only the evaluator knows these numbers. Each dark mark means a predicted return. Groups show one, two and three presses. Hover for the sequence.</p>'+table(['Measured answers','Goal A','Chosen endpoint B'],[['Return',strip(e.a),strip(e.b)],['Count',strip(e.countA),strip(e.countB)]])+table(['Method','Presses','Actual room','Reached goal?', 'World success'],K.map((k,j)=>[k,P[r.idx[i][j]]||'Stay',r.end[i][j],r.end[i][j]===r.goal[i]?'Yes':'No',pct(r.score[j])]))+'<details><summary>Sensor inputs and predictions rounded to three decimals</summary><p>B start '+vec(e.x)+'</p><p>A goal '+vec(e.goal)+'</p><p>Separate B goal '+vec(e.direct)+'</p>'+K.slice(0,6).map((k,j)=>'<p>'+k+' forecast '+vec(e.predictions[j])+'</p><p>Actual room’s noise-free B pattern '+vec(e.truth[j])+'</p>').join('')+e.steps.map((z,j)=>'<h4>Training example from '+(j?'B':'A')+' · button '+z.button+'</h4><p>Input '+vec(z.x)+'</p><p>Fitted forecast '+vec(z.forecast)+'</p><p>Observed next '+vec(z.target)+'</p>').join('')+'</details>'
}
$('run').onchange=()=>{const r=R[$('run').value];options('trial',r.examples.map(e=>e.i+' · '+(r.end[e.i][0]===r.goal[e.i]?'hit':'miss')));draw()}
$('trial').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Method','Mean success'],K.map((k,j)=>[k,pct(R.reduce((a,r)=>a+r.score[j],0)/R.length)]))
