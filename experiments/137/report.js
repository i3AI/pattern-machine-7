const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';$('branch').value='0';
const names={joint:'Joint',raw:'Raw',mode:'Mode',blind:'Blind',wait:'Wait',oracle:'Oracle'},act=x=>x?'Pulse':'Wait',num=x=>x.toFixed(4);
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,j=+$('branch').value,y=r.goal[i],m=r.learned,seq=[r.examples[i],r.intermediate[i]],state=r.states[i][+$('first').value],rep=r.representatives[j],v=r.terminal[y][j];
$('demo').innerHTML='<svg viewBox="0 0 560 136" width="100%">'+seq.map((q,k)=>q.map((x,t)=>'<g transform="translate('+(10+108*(t+k))+','+k*68+')"><rect width="101" height="37" rx="4" fill="hsl('+(x*137%360)+',62%,'+(35+15*(x%3))+'%)" stroke="'+(k+t===1+k?'black':'none')+'" stroke-width="3"/><text x="50" y="56" text-anchor="middle">'+x+' ('+m.t[x]+','+m.h[x]+')</text></g>').join('')).join('')+'</svg><p>Each color number is followed by its ordinary and pulse labels. Outlines mark the cells we can pulse. Target class '+y+' represented by color '+r.targets[y]+'.</p>'+table(['Method','Wait value','Pulse value','First','Second','Reward'],Object.entries(names).map(([k,l])=>{let z=r.models[k];return [l,...z.values[i].map(num),act(z.first[i]),act(z.second[i]),num(z.payoff[i])]}))+'<h3>One of the 64 possible branches</h3><p>After '+act(+$('first').value).toLowerCase()+', the three predicted preferred classes are '+state.toString(2).padStart(3,'0')+'. Branch '+j+' has label pairs '+rep.map(x=>m.t[x]+""+m.h[x]).join(' · ')+'. Its probability is '+(100*r.weights[state][j]).toFixed(3)+'%. Waiting here is worth '+num(v[0])+' and pulsing is worth '+num(v[1])+'.</p>';
}
$('stats').innerHTML=table(['Method','Value error','Agreement','Reward','Regret'],Object.entries(names).map(([k,l])=>[l,...['error','correct','reward','regret'].map(w=>num(DATA.rows.reduce((s,r)=>s+r.models[k].all[w],0)/DATA.rows.length))]));
for(let id of ['seed','first'])$(id).onchange=draw;
for(let id of ['item','branch'])$(id).oninput=draw;draw();
