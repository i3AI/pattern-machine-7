const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)

const names=['Series','Single','Parallel','Fixed first','Broken','Window'],hs=['Delayed','Prompt']
options('scene',hs);options('sample',['First','Worst Series decision']);options('lag',Array.from({length:8},(_,i)=>'Site '+i));options('region',hs.flatMap(v=>['Regret','Effect error'].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[n('sample')],i=n('region'),j=n('lag'),r=d.rates[a.t]
let plot='<svg role="img" aria-label="Learned rates across 320 blocks" viewBox="0 0 340 130" width="100%"><path d="M266 0V120" stroke="#778899"/>'+[0,7,1].map((h,l)=>'<polyline fill="none" stroke="'+['#008576','#b85c33','#7255bb'][l]+'" stroke-width="2" points="'+d.rates.map((v,b)=>(10+b)+','+(120-135*v[h][j])).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=plot+'<p>Measured rates for this site. Green is the first serial stage, orange the second, purple the single stage. The vertical line marks the start of frozen evaluation.</p><p>Block '+a.t+', tick '+a.j+', goal '+a.g+'. The reader gets messages from site '+j+' and site '+((j+1)%8)+'. Parallel sends two more numbers. Each plot uses its own scale.</p>'+signals([['Current sensors',a.x[j]],['First stage input after filtering',a.hist[0][j]],['True effects at 2 and 8 ticks',a.truth[j]],['Noisy answers',a.target[j]]])+table(['Model','Inputs to reader','Forecast','Choice','Regret'],names.map((v,l)=>[v,V(a.msg[l][j].slice(0,l===2?4:2)),V(a.p[l][j]),a.act[l],F(a.loss[l])]))+'<details><summary>All projection inputs and goal weights</summary>'+table(['Projection','Input','Output'],a.z.map((v,l)=>[names[l]||'Parallel second',V(a.hist[l][j]),F(v[j])]))+table(['Site','Goal weights','Actual',...names],a.goal.map((g,l)=>[l,V(g),V(a.truth[l]),...a.p.map(z=>V(z[l]))]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World','Always +1 regret',...names],values.map((v,j)=>[j,F(R[j].data[Math.floor(i/2)].baseline),...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
