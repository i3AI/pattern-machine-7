const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const r=DATA.rows[0],bin=x=>x.toString(2).padStart(6,'0'),f=x=>x.toFixed(5)
options('state',r.truth.map((_,j)=>bin(j)));$('state').value='23';options('button',['A','B']);options('bits',[0,1,2,3,4,5,6]);$('bits').value='3'
function draw(){
let x=+$('state').value,a=+$('button').value,h=+$('bits').value,K=['direct'+h,'fixed'+h,'timed','omit'],s=bin(x)+'X???',v=r.truth[x][a]
$('demo').innerHTML='<svg width="100%" viewBox="0 0 495 215">'+[...r.models.timed.masks,0].map((m,i)=>'<text x="5" y="'+(i*42+26)+'">'+(i===4?'Output':'After '+i)+'</text>'+s.slice(i,i+6).split('').map((c,j)=>'<rect x="'+(96+j*63)+'" y="'+(i*42+1)+'" width="55" height="36" rx="5" fill="'+(m&(32>>j)?'#70c8b2':i===4&&j<3?'#ffd49e':'#e4ece8')+'"/><text x="'+(117+j*63)+'" y="'+(i*42+25)+'">'+c+'</text>').join('')).join('')+'</svg>'+table(['Method','Positions from right at each step','Probability of correct first pair'],K.map(k=>[k,r.models[k].masks.map(m=>[1,2,3,4,5,6].filter(j=>m&(1<<(j-1))).join(',')||'none').join(' → '),f(r.models[k].prob[x][a].reduce((p,q,j)=>p+(v[j]?q:0),0))]))+'<details><summary>All 64 possible final memories</summary>'+table(['Final','True',...K],v.map((p,j)=>[bin(j),f(p),...K.map(k=>f(r.models[k].prob[x][a][j]))]))+'</details>'
$('stats').innerHTML=table(['Bits','Direct error','Fixed error'],Array.from({length:7},(_,j)=>[j,f(r.models['direct'+j].loss),f(r.models['fixed'+j].loss)]))
}
for(let id of ['state','button','bits'])$(id).onchange=draw;draw()
