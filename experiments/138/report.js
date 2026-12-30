const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={joint:'Joint',conditional:'Conditional',independent:'Independent',old:'Old',masked:'Masked',oracle:'Oracle'},act=x=>x?'Pulse':'Wait',num=x=>x.toFixed(4);
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,y=r.goal[i],m=r.learned,seq=[r.examples[i],r.intermediate[i]],state=r.code[i][+$('first').value];
$('demo').innerHTML='<svg viewBox="0 0 560 136" width="100%">'+seq.map((q,k)=>q.map((x,t)=>'<g transform="translate('+(10+108*(t+k))+','+k*68+')"><rect width="101" height="37" rx="4" fill="hsl('+(x*137%360)+',62%,'+(35+15*(x%3))+'%)" stroke="'+(k+t===1+k?'black':'none')+'" stroke-width="3"/><text x="50" y="56" text-anchor="middle">'+x+' ('+m.t[x]+','+m.h[x]+')</text></g>').join('')).join('')+'</svg><p>Each color number is followed by its ordinary and pulse labels. Outlines mark the cells we can pulse. Target class '+y+' represented by color '+m.t.indexOf(y)+'.</p>'+table(['Method','Wait value','Pulse value','First','Second','Reward'],Object.entries(names).map(([k,l])=>{let z=r.models[k];return [l,...z.values[i].map(num),act(z.first[i]),act(z.second[i]),num(z.payoff[i])]}))+'<p>Reversal rate estimated '+num(r.estimate)+' versus actual '+num(r.noise)+'. Estimated probability of pulse group 1 within ordinary classes 0 and 1 is '+r.rate.map(num).join(' and ')+'. Pulse label names may swap.</p>'+table(['Ordinary classes','Branch chance','Pulse works · estimate','Pulse works · truth'],r.mass[state].map((p,j)=>[j.toString(2).padStart(3,'0'),num(p),num(r.active[j]),num(r.actual[j])]));
}
$('stats').innerHTML=table(['Method','Value error','Agreement','Reward','Regret'],Object.entries(names).map(([k,l])=>[l,...['error','agree','reward','regret'].map(w=>num(DATA.rows.reduce((s,r)=>s+r.models[k][w],0)/DATA.rows.length))]));
for(let id of ['seed','first'])$(id).onchange=draw;
for(let id of ['item'])$(id).oninput=draw;draw();
