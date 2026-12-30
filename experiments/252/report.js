const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],f=x=>x.toFixed(4),pct=x=>(100*x).toFixed(1)+'%',get=()=>R[+$('item').value][W[+$('world').value]]
options('world',W);options('item',R.map(r=>r.seed))
function draw(){
let w=W[+$('world').value],r=get(),c=r.cases[+$('step').value],avg=fn=>R.reduce((s,v)=>s+fn(v[w]),0)/R.length
$('demo').innerHTML='<p>Names · '+c.b.join(', ')+' · Button '+('AB'[c.a])+' · True current name '+c.x+' · Next name '+c.y+'</p><p>Probability assigned to the actual next name</p><svg width="100%" viewBox="0 0 580 198">'+r.names.map((k,j)=>'<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="100" y="'+(j*32+4)+'" height="23" width="'+(390*c.q[j][c.y])+'" fill="#55b999"/><text x="500" y="'+(j*32+22)+'">'+pct(c.q[j][c.y])+'</text>').join('')+'</svg>'+table(['Method','Current probabilities in display order','Most likely next name'],r.names.map((k,j)=>[k,c.p[j].map(f).join(' · '),c.q[j].indexOf(Math.max(...c.q[j]))]))+'<details><summary>Full next-name predictions in numerical order from zero</summary>'+table(['Method','Distribution'],r.names.map((k,j)=>[k,c.q[j].map(f).join(' · ')]))+'</details>'
$('stats').innerHTML=table(['Method','First two','Eight','Last two','Identification with eight','Lookups'],r.names.map((k,j)=>[k,...[0,1,2].map(i=>f(avg(v=>v.loss[j][i]))),pct(avg(v=>v.hits[j][1])),avg(v=>v.lookups[j]).toFixed(1)]))
}
function resetStep(){options('step',get().cases.map(c=>c.t+(c.failure?' · Full correct, Feedback wrong':'')));$('step').value='2';draw()}
$('world').onchange=$('item').onchange=resetStep;$('step').onchange=draw;resetStep()
