const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,f=x=>x.toFixed(6)
options('world',['Original','Changed']);options('item',R.map(r=>r.seed));options('step',[1,2,3,4])
function draw(){
let w=+$('world').value?'shift':'same',r=R[+$('item').value][w],i=+$('step').value,M=Object.entries(r.models)
function grid(a,x,y,d){return a.map((row,j)=>row.map((v,k)=>'<rect x="'+(x+d*k)+'" y="'+(y+d*j)+'" width="'+(d-1)+'" height="'+(d-1)+'" fill="'+(v?'#167970':'#dee9e6')+'"/>').join('')).join('')}
$('demo').innerHTML='<svg viewBox="0 0 570 290" width="100%"><text x="8" y="22">Input · green cells are on</text>'+grid(r.inputs[i],8,36,20)+'<rect x="88" y="116" width="80" height="80" fill="none" stroke="#dc701d" stroke-width="4"/><text x="290" y="42">Center after eight ticks</text>'+grid(r.later[i],316,62,42)+'<text x="290" y="260">Actual fraction '+r.actual[i].toFixed(3)+'</text></svg><p>Expected fraction '+f(r.target[i])+'. The orange outline marks the center. Each method also uses its eight neighbors.</p>'+table(['Method','Center message or bits','Prediction'],M.map(([k,m])=>[k,String(m.code[i]),f(m.pred[i])]))+'<p>Next large message after four ticks · '+r.next[i]+'. Linear scores can fall outside the probability range.</p>'+table(['Evidence','Scores for messages 0–3'],r.closure.map((c,j)=>[j?'Messages and cells':'Messages',c.pred[i].map(f).join(' · ')]))
$('stats').innerHTML=table(['Method','Expected','Observed','Width'],M.map(([k,m])=>[k,...['error','observed'].map(v=>f(R.reduce((s,x)=>s+x[w].models[k][v],0)/R.length)),m.width]))
}
for(let id of ['world','item','step'])$(id).onchange=draw;draw()
