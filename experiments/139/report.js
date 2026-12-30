const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={select:'Selected',unsplit:'Unsplit',pair0:'Left + center',pair1:'Left + right',pair2:'Center + right',single0:'Left',single1:'Center',single2:'Right',single:'Single',bits:'Bits',known:'Known',given:'Given',direct:'Direct'},act=x=>x?'Pulse':'Wait';
function draw(){
const r=DATA.rows[$('seed').value],n=$('family').value,d=r[n],i=+$('item').value,y=+$('goal').value,q=r.test[i],pair=({pair0:[0,1],pair1:[0,2],pair2:[1,2]})[d.pick]||[],match=p=>p.reduce((s,v,j)=>s+(r.code[j]===y?v:0),0),fmt=x=>x.toFixed(4);
$('demo').innerHTML='<svg viewBox="0 0 480 82" width="100%">'+q.map((x,t)=>'<rect x="'+(160*t+5)+'" y="5" width="150" height="50" rx="5" fill="hsl('+(x*137%360)+',62%,'+(35+15*(x%3))+'%)" stroke="'+(pair.includes(t)?'black':'none')+'" stroke-width="4"/><text x="'+(160*t+80)+'" y="77" text-anchor="middle">'+['Left','Center','Right'][t]+' '+x+'</text>').join('')+'</svg><p>Ordinary bits '+q.map(x=>r.code[x]).join('')+' · chosen '+names[d.pick]+' · actual '+(n==='inert'?'no effect':names['pair'+r.pos])+'. Goal example color '+r.targets[y]+'. Best decision '+act(d.optimal[i][y])+'.</p>'+table(['Model','Row','Wait','Pulse','Choice'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,k==='direct'?'Unseen':m.inputs[i],fmt(match(r.ordinary[i])),fmt(match(m.outputs[i])),act(m.choices[i][y])]}))+'<details><summary>Next color probabilities</summary>'+table(['Model',...r.classes.map((_,j)=>j)],[['Ordinary',...r.ordinary[i].map(fmt)],['Pulse truth',...d.truth[i].map(fmt)],...Object.entries(names).map(([k,l])=>[l,...d.models[k].outputs[i].map(fmt)])])+'</details>';
$('stats').innerHTML=table(['Model','Total variation','Reward','Regret'],['select','unsplit','bits','single','direct','known','given'].map(k=>[names[k],...['tv','reward','regret'].map(w=>(DATA.rows.reduce((s,r)=>s+r[n].models[k][w],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['seed','goal','family'])$(id).onchange=draw;
$('item').oninput=draw;draw();
