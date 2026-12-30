const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('lamp',Array.from({length:12},(_,i)=>i));$('item').value='0';
const names={select:'Selected',binary:'Binary',single:'Single',known:'Known',direct:'Direct'},colors=['#08766b','#875aa3','#a54828','#355892','#695f36'];
function draw(){
let w=$('world').value,r=DATA.rows[$('seed').value][w],i=+$('item').value,j=+$('lamp').value,q=[Math.floor(r.test[i]/24),r.test[i]%24],t=q.map(v=>r.classes[v]);
$('demo').innerHTML='<svg viewBox="0 0 696 92" width="100%">'+[r.classes,r.models.select.g].map((row,y)=>row.map((x,z)=>'<g transform="translate('+(29*z+2)+','+(38*y+20)+')">'+(y?'':'<text x="12" y="-5" text-anchor="middle" font-size="12">'+z+'</text>')+'<rect width="24" height="31" rx="3" fill="'+colors[x]+'" stroke="'+(q.includes(z)?'black':'none')+'" stroke-width="3"/><text x="12" y="21" text-anchor="middle" fill="white">'+x+'</text></g>').join('')).join('')+'</svg><p>Colors '+q.join(' → ')+' · types '+t.join(' → ')+' · favored lamp '+r.lamps[r.rule[t[0]][t[1]]]+'.</p>'+table(['Model','Counts','Input groups','Output group','Chance of '+j,'True'],Object.entries(names).map(([k,l])=>{let m=r.models[k],g=m.g?q.map(x=>m.g[x]):null;return [l,g?m.k+' → '+m.m:'Pooled',g?g.join(' → '):q.join(' → '),g?m.u[g[0]*m.k+g[1]]:'—',m.outputs[i][j].toFixed(4),r.truth[i][j].toFixed(4)]}))+'<details><summary>All lamp probabilities and count choices</summary>'+table(['Method',...r.truth[i].map((_,j)=>j)],[['True',...r.truth[i].map(x=>x.toFixed(3))],...Object.entries(names).map(([k,l])=>[l,...r.models[k].outputs[i].map(x=>x.toFixed(3))])])+table(['Earlier trials','Input groups','Outcome groups'],r.history.map((v,j)=>[128*(j+1),...v]))+'</details>';
$('stats').innerHTML=table(['Method','Error','Full recovery'],Object.entries(names).map(([k,l])=>[l,(DATA.rows.reduce((s,v)=>s+v[w].models[k].tv,0)/DATA.rows.length).toFixed(5),k==='direct'?'—':DATA.rows.filter(v=>v[w].models[k].correct).length+' / 20']));
}
for(let id of ['world','lamp','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
