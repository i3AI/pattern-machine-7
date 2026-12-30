const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));options('budget',[8192,65536]);options('delay',[1,4,16]);options('method',keys);options('state',Array.from({length:32},(_,i)=>i));options('goal',['Random reward','Dial 0, both off','Slower on','Fast on'])
$('budget').value='1';$('goal').value='3'
function draw(){
let row=DATA.rows[$('seed').value],b=+$('budget').value,h=+$('delay').value,r=row.budgets[b][h],j=+$('state').value,i=+$('goal').value,m=r.models[keys[$('method').value]],F=m.forecast[m.mapping[j]]
$('demo').innerHTML='<svg viewBox="0 0 520 180" width="100%"><circle cx="50" cy="52" r="36" fill="none" stroke="#888"/><path d="M50 52V20" transform="rotate('+90*(j>>3)+' 50 52)" stroke="#00776f" stroke-width="6"/>'+[4,2].map((bit,l)=>'<circle cx="'+(140+110*l)+'" cy="40" r="16" fill="'+(j&bit?'#ffb94d':'#ddd')+'"/><text x="'+(140+110*l)+'" y="80" text-anchor="middle">'+(l?'Fast':'Slower')+(j&bit?' on':' off')+'</text>').join('')+F.map((p,a)=>p.map((x,n)=>'<rect x="'+(n*16+a*7)+'" y="'+(159-130*x)+'" width="6" height="'+130*x+'" fill="'+(a?'#c77c18':'#00776f')+'"/>').join('')).join('')+'</svg><p>Teal A · gold B · symbols 0 through 31. Rewarding symbols '+row.goals.flatMap((v,n)=>v[i]?[n]:[]).join(', ')+'</p>'+table(['Method','Group','A','B','Choice'],[...keys,'optimal'].map(k=>{let t=r.models[k],c=t?t.mapping[j]:null,q=(t?t.q[c]:r.optimal[j]).map(v=>v[i]);return [k,c??'—',...q.map(f),q[1]>q[0]?'B':'A']}))
$('stats').innerHTML=table(['Method','Groups','Actions','Error','Regret','Single configuration','Slower','Fast'],keys.map(k=>[k,...['n','actions','tv','regret','single','mid','fast'].map(x=>f(DATA.rows.reduce((s,t)=>s+t.budgets[b][h].models[k][x],0)/20))]))
}
for(let id of ['seed','budget','goal','delay','method','state'])$(id).onchange=draw;draw()
