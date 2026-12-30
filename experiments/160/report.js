const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(3),name=k=>k.split('_').map(s=>s[0].toUpperCase()+s.slice(1)).join(' '),keys=Object.keys(DATA.rows[0].mean.shared)
function get(){let r=DATA.rows[$('seed').value];return [r,r[$('world').value][$('task').value]]}
function reset(){options('item',get()[1].test);draw()}
function draw(){
let [r,t]=get(),i=+$('item').value,j=t.test[i],[[g],h]=r.maps.given
$('demo').innerHTML='<p>Task '+$('task').value+' · name '+j+' · preferred button '+t.target[i]+'. Each cell shows how often feedback favored button 1, out of all trials. The gold cell had no training trials. These true groups are available to Given only.</p><svg viewBox="0 0 560 126" width="100%">'+Array.from({length:8},(_,b)=>{let a=b%4,c=Math.floor(b/4),v=t.train.map((n,l)=>g[n]===a&&h[n]===c?+(t.actions[l]===t.rewards[l]):-1).filter(y=>y>=0),x=5+138*a,y=3+61*c;return '<rect x="'+x+'" y="'+y+'" rx="6" width="133" height="56" fill="'+(g[j]===a&&h[j]===c?'#ffcc72':'#d4ebe6')+'"/><text x="'+(x+66)+'" y="'+(y+21)+'" text-anchor="middle">Group '+a+' · '+(c?'slow':'fast')+'</text><text x="'+(x+66)+'" y="'+(y+43)+'" text-anchor="middle">'+v.reduce((s,z)=>s+z,0)+' / '+v.length+'</text>'}).join('')+'</svg>'+table(['Method','Movement groups','Has evidence in cell','P(1 preferred)','Choice'],keys.map(k=>{let a=t.models[k],p=a.pred[i];return [name(k),new Set(r.maps[k.split('_')[0]][0][a.index]).size,a.direct[i]?'Yes':'No',f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>Input trials and passive stream</summary>'+table(['Name','Button','Reward'],t.train.map((v,b)=>[v,t.actions[b],t.rewards[b]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Shared','Independent'],keys.map(k=>[name(k),...['shared','independent'].map(w=>['accuracy','confidence','error'].map(m=>f(DATA.rows.reduce((s,r)=>s+r.mean[w][k][m],0)/20)).join(' / '))]))
$('task').value='0';$('seed').onchange=$('world').onchange=$('task').oninput=reset;$('item').onchange=draw;reset()
