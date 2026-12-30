const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,bin=v=>v.toString(2).padStart(6,'0'),f=x=>x.toFixed(6)
options('item',R.map(x=>x.seed));options('state',[0,1,2]);options('button',['A','B'])
function draw(){
let r=R[+$('item').value],i=+$('state').value,a=+$('button').value,M=Object.entries(r.models),pair=x=>x.map(f).join(' / ')
$('demo').innerHTML=r.models.timed.groups.map((g,t)=>'<p>Step '+t+' · message '+g[i]+'</p><div style="display:flex;gap:6px;flex-wrap:wrap">'+g.flatMap((z,j)=>z===g[i]?['<div style="background:'+(j===i?'#70c8b2':'#e4ece8')+';padding:6px">'+j+'<br><code>'+bin(r.s[j])+'</code></div>']:[]).join('')+'</div>').join('')+table(['Method','Reward A / B','Pick','Actual reward A / B'],M.map(([k,m])=>[k,pair(m.values[i]),m.values[i][0]>=m.values[i][1]?'A':'B',pair(r.values[i])]))+'<details><summary>Forecast for each final name and the reward list</summary>'+table(['Name','Reward','Truth',...M.map(x=>x[0])],r.goal.map((v,j)=>[j,f(v),f(r.target[i][a][j]),...M.map(([k,m])=>f(m.probs[i][a][j]))]))+'</details>'
$('stats').innerHTML=table(['Method','Messages by step','Error','Lost reward','Entries','Assignments'],M.map(([k,m])=>[k,m.sizes.join(' → ')||'All names',...['error','regret'].map(v=>f(R.reduce((s,x)=>s+x.models[k][v],0)/R.length)),m.stored,m.maps]))
}
for(let id of ['item','state','button'])$(id).onchange=draw;draw()
