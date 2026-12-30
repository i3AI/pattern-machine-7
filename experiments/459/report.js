const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Transfer','Local','Detail','Hold','Wrong','Lower','Table'],pct=x=>(100*x).toFixed(1)+'%',vec=x=>x.map(t=>t.toFixed(3)).join(', ')
options('run',R.map(r=>r.seed));options('method',K);options('horizon',[1,4])
function draw(){
 const r=R[$('run').value],o=r.out[$('horizon').value],e=o.examples[$('trial').value],i=e.i,j=+$('method').value
 const strip=x=>'<svg viewBox="0 0 480 22" width="100%">'+x.map((v,k)=>'<rect x="'+k*20+'" width="18" height="20" fill="#08695c" opacity="'+(.08+.92*Math.max(0,Math.min(1,v)))+'"><title>'+v+'</title></rect>').join('')+'</svg>'
 $('trace').innerHTML='<p>Start '+Math.floor(i/81)+', press '+e.actions.join(' → ')+', actual room <b>'+o.goal[i]+'</b>. Darker means closer to yes. Colors clip at zero and one. Scores use full values.</p>'+table(['Source','24 answers'],[['Input B',strip(e.code)],[K[j],strip(e.outputs[j])],['Observed B',strip(e.target)]])+table(['Method','Estimated room','Error'],K.map((k,m)=>[k,o.rooms[i][m],o.err[i][m].toFixed(6)]))+'<details><summary>Readings and outputs rounded to three decimals</summary><p>Initial B '+vec(e.x)+'</p><p>Initial answers '+vec(e.code)+'</p><p>'+K[j]+' output '+vec(e.outputs[j])+'</p><p>Correct answers '+vec(e.target)+'</p><p>Lower forecast '+vec(e.raw)+'</p><p>Detail forecast '+vec(e.detail)+'</p><p>Actual B picture '+vec(e.photo)+'</p></details>'
}
$('run').onchange=$('horizon').onchange=()=>{const o=R[$('run').value].out[$('horizon').value];options('trial',o.examples.map(e=>e.i+' · Transfer '+(o.rooms[e.i][0]===o.goal[e.i]?'hit':'miss')));draw()}
$('method').onchange=$('trial').onchange=draw;$('run').onchange()
const avg=(key,i,j)=>R.reduce((a,r)=>a+r[key][i][j],0)/R.length
$('scores').innerHTML=table(['Method','One press','Four presses','Error at one','Error at four'],K.map((k,j)=>[k,...[0,1].map(i=>pct(avg('acc',i,j))),...[0,1].map(i=>avg('mse',i,j).toFixed(6))]))
