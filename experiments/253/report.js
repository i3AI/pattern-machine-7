const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],f=x=>x.toFixed(5)
options('world',W);options('item',R.map(r=>r.seed));options('step',[1,2,3,4])
function draw(){
let w=W[+$('world').value],r=R[+$('item').value][w],c=r.cases,i=+$('step').value,M=Object.entries(r.models),pair=v=>v.map(f).join(' / '),target=c.truth[i]
$('demo').innerHTML='<p>Candidate names and probabilities · '+c.candidates[i].map((x,j)=>x+' ('+f(c.posterior[i][j])+')').join(', ')+'</p><p>True name '+c.state[i]+', recorded press '+('AB'[c.action[i]])+', next name '+c.one[i]+', fourth name '+c.four[i]+'. Bars show probability assigned to the fourth name. Button choices below use a new goal independent of the recorded press.</p><svg width="100%" viewBox="0 0 580 230">'+M.map(([k,m],j)=>'<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="100" y="'+(j*32+4)+'" height="23" width="'+(390*m.prob[i][c.four[i]])+'" fill="#55b999"/><text x="500" y="'+(j*32+22)+'">'+f(m.prob[i][c.four[i]])+'</text>').join('')+'</svg>'+table(['Method','Code','Predicted reward A / B','Choice','True reward A / B'],M.map(([k,m])=>[k,m.codes?m.codes[i]:'All',pair(m.values[i]),m.values[i][1]>m.values[i][0]?'B':'A',pair(target)]))+'<details><summary>Reward list and predictions by name, starting at zero</summary>'+table(['Source','Values'],[['Reward',c.goal.map(f).join(' · ')],...M.flatMap(([k,m])=>[...(m.earlyProb?[[k+' next',m.earlyProb[i].map(f).join(' · ')]]:[]),[k+' fourth',m.prob[i].map(f).join(' · ')]])])+'</details>'
$('stats').innerHTML=table(['Model','Next loss','Fourth loss','Lost reward','Distance','Codes used'],M.map(([k,m])=>[k,...['early','loss','regret','dist','used'].map(v=>m[v]==null?'—':f(R.reduce((s,x)=>s+x[w].models[k][v],0)/R.length))]))
}
for(let id of ['world','item','step'])$(id).onchange=draw;draw()
