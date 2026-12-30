const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));options('state',Array.from({length:32},(_,i)=>i));options('condition',['Costly exception','Uniform control']);$('state').value='2'
function draw(){
let row=DATA.rows[$('seed').value],j=+$('state').value,control=+$('condition').value,r=control?row.null:row.models,p=!control&&j<8&&(j&2)?.08:.002
$('demo').innerHTML='<svg viewBox="0 0 520 100" width="100%"><circle cx="50" cy="52" r="36" fill="none" stroke="#888"/><path d="M50 52V20" transform="rotate('+90*(j>>3)+' 50 52)" stroke="#00776f" stroke-width="6"/>'+[4,2].map((bit,l)=>'<circle cx="'+(140+110*l)+'" cy="40" r="16" fill="'+(j&bit?'#ffb94d':'#ddd')+'"/><text x="'+(140+110*l)+'" y="80" text-anchor="middle">'+(l?'Fast':'Slower')+(j&bit?' on':' off')+'</text>').join('')+'</svg><p>True light chance after A '+f(p)+' · A payoff '+f(.04-p)+' · B payoff 0</p>'+table(['Method','Group','Light chance','A estimate','Choice','Actual expected payoff'],keys.map(k=>{let m=r[k],c=m.mapping[j],v=m.rates[c];return [k,c,f(v),f(.04-v),v<=.04?'A':'B',f(v<=.04?.04-p:0)]}))
}
$('stats').innerHTML=table(['Method','Groups','Actions','A on risky starts','B elsewhere','Regret','Error'],keys.map(k=>[k,...['n','actions','hazard','ordinary','regret','error'].map(x=>(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/20).toFixed(6))]))
for(let id of ['seed','condition','state'])$(id).onchange=draw;draw()
