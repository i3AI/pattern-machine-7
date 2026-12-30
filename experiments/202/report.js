const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('state',Array.from({length:32},(_,i)=>i));options('goal',['Faster · 3 ticks','Slower · 12 ticks'])
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('state').value,i=+$('goal').value,h=i?'slow':'fast'
$('demo').innerHTML='<svg width="100%" viewBox="0 0 540 90">'+['Persistent','Slower','Faster','Unstable'].map((s,l)=>'<circle cx="'+(66+l*135)+'" cy="30" r="20" fill="'+(j&(16>>l)?'#ffb94d':'#ccc')+'"/><text x="'+(66+l*135)+'" y="76" text-anchor="middle">'+s+'</text>').join('')+'</svg><p>Active delays '+r.trace.map(v=>v.chosen||'stop').join(' → ')+' · Original delays '+r.original.map(v=>v.chosen||'stop').join(' → ')+'</p>'+table(['Delay','First groups','Error','Cost','Total','Second groups','Total 2'],r.trace[0].rows.map((t,l)=>[t.h||'Keep',t.n,f(t.loss),f(t.cost),f(t.score),r.trace[1]?.rows[l].n??'—',r.trace[1]?f(r.trace[1].rows[l].score):'—']))+table(['Method','Code','A','B','Choice'],[...keys,'optimal'].map(k=>{let m=r.models[k]?.[h],c=m?.mapping[j],q=m?m.q[c]:r.models.raw[h].optimal[j];return [k,c??'—',...q.map(f),q[1]>q[0]?'B':'A']}))
}
$('stats').innerHTML=table(['Method','Groups 3','Correct 3','Regret 3','Groups 12','Correct 12','Regret 12'],keys.map(k=>[k,...['fast','slow'].flatMap(h=>['n','accuracy','regret'].map(x=>f(DATA.rows.reduce((s,t)=>s+t.models[k][h][x],0)/20)))]))
for(let id of ['seed','state','goal'])$(id).onchange=draw;draw()
