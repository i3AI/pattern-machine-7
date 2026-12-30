const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],f=x=>x.toFixed(5)
options('world',W);options('item',R.map(r=>r.seed));options('step',[1,2,3,4])
function draw(){
let w=W[+$('world').value],r=R[+$('item').value][w],i=+$('step').value,M=Object.entries(r.models),avg=fn=>R.reduce((s,x)=>s+fn(x[w]),0)/R.length
$('demo').innerHTML='<p>Previous message '+r.previous[i]+' then '+('AB'[r.prevAction[i]])+'. Current message '+r.code[i]+' then '+('AB'[r.action[i]])+'. Next message '+r.next[i]+'. True name four steps later '+r.name[i]+'.</p><p>Private names and weights · '+r.candidates[i].map((x,j)=>x+' ('+f(r.belief[i][j])+')').join(', ')+'</p><p>Probability assigned to the outcome that occurred. Teal bars predict messages. Orange bars predict later names.</p><svg width="100%" viewBox="0 0 580 325">'+M.map(([k,m],j)=>{let p=m.prob[i][j<6?r.next[i]:r.name[i]];return '<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="120" y="'+(j*32+4)+'" height="23" width="'+(370*p)+'" fill="'+(j<6?'#39987c':'#cf7944')+'"/><text x="500" y="'+(j*32+22)+'">'+f(p)+'</text>'}).join('')+'</svg><details><summary>All predicted probabilities from index zero</summary>'+table(['Model','Distribution'],M.map(([k,m])=>[k,m.prob[i].map(f).join(' · ')]))+'</details>'
$('stats').innerHTML=table(['Model','Target','Observed loss'],M.map(([k,m],j)=>[k,j<6?'Next message':'Fourth name',f(avg(x=>x.models[k].loss))]))+'<p>Detail after correcting for simulation noise · '+f(avg(x=>x.models.detail.corrected))+'. Extra loss from omitting private evidence · '+f(avg(x=>x.models.markov.loss-x.models.detail.corrected))+'.</p>'
}
for(let id of ['world','item','step'])$(id).onchange=draw;draw()
