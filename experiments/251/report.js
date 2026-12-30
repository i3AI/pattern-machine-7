const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,f=x=>x.toFixed(5)
options('world',R.map(r=>r.world));options('goal',[1,2,3])
function draw(){
let r=R[+$('world').value],i=+$('goal').value,t=+$('state').value,M=Object.entries(r.models),trace=r.models.pair.trace
$('demo').innerHTML='<p>Final rewards in state order, rounded · '+r.goals[i].map(f).join(', ')+'</p>'+table(['Method','Presses','Prediction','Actual expectation','Optimum'],M.map(([k,m])=>{let e=m.examples[i];return [k,e.seq[t],f(e.pred[t]),f(e.actual[t]),f(r.target[i][t])]}))
$('stats').innerHTML='<svg width="100%" viewBox="0 0 580 105">'+trace.map(({h,left},j)=>'<text x="3" y="'+(j*34+22)+'">'+h+' presses</text><rect x="105" y="'+(j*34+4)+'" height="23" width="350" fill="#e4e6e7"/><rect x="105" y="'+(j*34+4)+'" height="23" width="'+(350*left/2**h)+'" fill="#55b999"/><text x="468" y="'+(j*34+22)+'">'+left+' of '+2**h+'</text>').join('')+'</svg><p>'+trace.map(t=>t.dup?t.dup.join(' = '):'No match at length '+t.h).join(' · ')+'</p>'+table(['Method','Products','Inspections','1 goal','96 goals','Stored','Final plans'],M.map(([k,m])=>[k,m.mul,m.read,m.single,m.work,m.stored,Math.round(m.candidates)]))
}
function resetState(){options('state',R[+$('world').value].goals[0].map((_,j)=>j+1));draw()}
$('world').onchange=resetState;$('state').onchange=$('goal').onchange=draw;resetState()
