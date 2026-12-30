const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(4),rules=['shared','independent','reversed'],button=x=>x?'B':'A'
options('seed',DATA.rows.map(r=>r.seed));options('item',[1,2,3,4,5]);options('mode',Array.from({length:15},(_,i)=>i));options('rule',rules)
function draw(){
let r=DATA.rows[$('seed').value].examples[$('item').value],i=+$('mode').value,j=+$('rule').value,t=r.targets[j][i]
$('demo').innerHTML='<p>Teal shows the labeled symbol. Gold shows the test symbol. Each pair of bars corresponds to one possible next event code.</p><svg viewBox="0 0 720 150" width="100%">'+[r.training[i],r.profiles[i]].map((a,k)=>a.map((v,n)=>'<rect x="'+(8*n+4*k)+'" y="'+(140-135*v)+'" width="3.5" height="'+135*v+'" fill="'+(k?'#dc9622':'#00776f')+'"/>').join('')).join('')+'</svg>'+table(['Input','Symbol','First code','Second code','Preferred'],[['Labeled',r.support[i],r.labeledFirst[i],r.labeledSecond[i],button(r.labels[i])],['Test',r.queries[i],r.first[i],r.second[i],button(t)]])+table(['Method','P(B)','Button','Correct'],keys.map(k=>{let p=r.answers[k][i];return [k,f(p),button(p>.5),Number(p>.5)===t?'Yes':'No']}))
}
$('stats').innerHTML=table(['Method','Shared','Independent','Reversed','Error shared','Error independent','Error reversed'],keys.map(k=>[k,...['accuracy','error'].flatMap(x=>rules.map(h=>f(DATA.rows.reduce((s,r)=>s+r.models[k][h][x],0)/20)))]))
for(let id of ['seed','item','mode','rule'])$(id).onchange=draw;draw()
