const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={group:'Group',simple:'Simple',given:'Given',passive:'Passive',raw:'Raw',individual:'Individual',table:'Table',never:'Never'},color=v=>'hsl('+(v*137%360)+',62%,'+(35+15*(v%3))+'%)';
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,j=+$('goal').value,q=r.keys[i],bits=q.map(v=>r.code[v]).join(''),u=r.upper[parseInt(bits,2)];
$('demo').innerHTML='<svg viewBox="0 0 480 84" width="100%">'+q.map((x,t)=>'<rect x="'+(160*t+5)+'" y="5" width="150" height="50" rx="5" fill="'+color(x)+'" stroke="'+(t!==1?'black':'none')+'" stroke-width="4"/><text x="'+(160*t+80)+'" y="77" text-anchor="middle">'+['Left','Center','Right'][t]+' '+x+'</text>').join('')+'</svg><p>Outer colors have true response labels '+[q[0],q[2]].map(x=>r.models.given.code[x]).join(' and ')+'. Target example color '+r.targets[j]+'. Passive groups '+bits+' → '+u+'.</p>'+table(['Method','Group pair','Wait','Pulse','Choice','Best'],Object.entries(names).map(([k,l])=>{let m=r.models[k];return [l,m.code?[q[0],q[2]].map(x=>m.code[x]).join(' → '):'—',...m.chance[i].map(x=>(j?x:1-x).toFixed(3)),m.choices[i][j]?'Pulse':'Wait',r.optimal[i][j]?'Pulse':'Wait']}))+'<details><summary>Passive forecast for each color</summary>'+table(['Color','Class','Probability'],r.distribution[u].map((v,c)=>[c,r.code[c],v.toFixed(4)]))+'</details>';
}
$('stats').innerHTML=table(['Method','Capture','Waste','Reward','Regret'],Object.entries(names).map(([k,l])=>[l,...['take','waste','reward','regret'].map(w=>(DATA.rows.reduce((s,r)=>s+r.models[k][w],0)/DATA.rows.length).toFixed(5))]));
for(let id of ['seed','goal'])$(id).onchange=draw;
$('item').oninput=draw;draw();
