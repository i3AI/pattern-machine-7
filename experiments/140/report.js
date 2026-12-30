const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={select:'Selected',unsplit:'Unsplit',split:'Split',counts:'Counts',given:'Given'},act=x=>x?'Pulse':'Wait';
function draw(){
let r=DATA.rows[$('seed').value],w=$('widthSel').value,n=$('mode').value+$('kind').value,b=r[w],d=b[n],i=+$('item').value,q=b.test[i],y=+$('goal').value,match=p=>p.reduce((s,v,j)=>s+(r.classes[j]===y?v:0),0).toFixed(3);
$('demo').innerHTML='<svg viewBox="0 0 570 156" width="100%">'+[...d.practice,q].map((row,j)=>'<text x="2" y="'+(j*52+29)+'">'+(j<2?'Practice '+(j+1):'Test')+'</text>'+row.map((x,k)=>'<g transform="translate('+(110+k*68)+','+(j*52+3)+')"><rect width="60" height="40" rx="4" fill="hsl('+(x*137%360)+',62%,'+(35+15*(x%3))+'%)" stroke="'+(b.pos.includes(k)&&$('kind').value==='active'?'black':'none')+'" stroke-width="3"/><text x="30" y="26" text-anchor="middle" fill="white">'+x+'</text></g>').join('')+(j<2?'<text x="460" y="'+(j*52+29)+'">Output '+d.observed[j]+'</text>':'')).join('')+'</svg><p>Learned labels '+q.map(x=>d.code[x]).join('')+' · simulator labels '+q.map(x=>b.h[x]).join('')+' · '+d.support+' comparable contexts · selected '+names[d.pick]+'. Best decision '+act(d.optimal[i][y])+'.</p>'+table(['Method','Row','Wait','Pulse','Decision'],Object.entries(names).map(([k,l])=>[l,d.models[k].inputs[i],match(d.passive[i]),match(d.models[k].outputs[i]),act(d.models[k].act[i][y])]))+'<details><summary>All 16 output probabilities</summary>'+table(['Method',...r.classes.map((_,j)=>j)],[['Ordinary',...d.passive[i].map(x=>x.toFixed(3))],['Pulse truth',...d.truth[i].map(x=>x.toFixed(3))],...Object.entries(names).map(([k,l])=>[l,...d.models[k].outputs[i].map(x=>x.toFixed(3))])])+'</details>';
$('stats').innerHTML=table(['Method','Total variation','Regret'],Object.entries(names).map(([k,l])=>[l,...['tv','regret'].map(t=>(DATA.rows.reduce((s,x)=>s+x[w][n].models[k][t],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['seed','widthSel','mode','kind','goal'])$(id).onchange=draw;
$('item').oninput=draw;draw();
