const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('key',Array.from({length:16},(_,i)=>i));$('item').value='0';$('frame').value='0';
const names={online:'Online',rebuild:'Rebuild',raw:'Raw',given:'Given'},color=x=>'hsl('+(x*137%360)+',62%,'+(35+x%3*15)+'%)';
function draw(){
let r=DATA.rows[$('seed').value],w=r,i=+$('item').value,j=+$('key').value,f=+$('frame').value,q=r.test[i];
$('demo').innerHTML='<svg viewBox="0 0 640 152" width="100%">'+[w.frames[f],w.actions[f],w.frames[f+1],q].map((row,t)=>row.map((x,z)=>'<rect x="'+(640*z/row.length)+'" y="'+[1,32,50,102][t]+'" width="'+640/row.length+'" height="'+[29,16,29,42][t]+'" fill="'+(t===1?x?'#222':'#eee':color(x))+'"/>').join('')).join('')+'</svg><p>Test colors '+q.join(' → ')+' · true label pairs '+q.map(x=>w.classes.map(h=>h[x]).join('')).join(' → ')+' · '+r.size+' unseen patches.</p>'+table(['Model','Input','Upper group','Chance of '+j,'Truth'],Object.entries(names).map(([a,l])=>{let b=a==='counts'?'repeat':a;return [l,b==='direct'?q.join(' '):q.map(x=>r.code[b][x].toString(2).padStart(2,'0')).join(' '),r.labels[a]?r.labels[a][r.inputs[a][i]]:'—',r.outputs[a][i][j].toFixed(4),r.truth[i][j].toFixed(4)]}))+table(['Color','True','Raw','Online'],r.classes[0].map((v,x)=>[x,...['given','raw','online'].map(k=>r.code[k][x].toString(2).padStart(2,'0'))]))+'<details><summary>Full color predictions</summary>'+table(['Method',...w.classes[0].map((_,j)=>j)],[['Ordinary',...r.ordinary[i].map(x=>x.toFixed(3))],['Truth',...r.truth[i].map(x=>x.toFixed(3))],...Object.entries(names).map(([a,l])=>[l,...r.outputs[a][i].map(x=>x.toFixed(3))])])+'</details>';
$('stats').innerHTML=table(['Method','Live','Unseen','Bit agreement','Full agreement'],Object.entries(names).map(([a,l])=>[l,...['live','tv','agreement'].map(m=>(DATA.rows.reduce((s,x)=>s+x[m][a],0)/DATA.rows.length).toFixed(5)),DATA.rows.filter(x=>x.equivalent[a]).length+' / 20']));
}
for(let id of ['key','seed'])$(id).onchange=draw;
for(let id of ['item','frame'])$(id).oninput=draw;draw();
