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
const names=['Both','Local','Replay','Shuffle','Final','Frozen','Rich','Given']
const stages=['Before','4 blocks','32 blocks'].flatMap(b=>['Changed setting','Stable setting'].map(c=>b+' · '+c))
options('scene',stages);options('sample',['First menu','Highest Both regret']);options('lag',Array.from({length:8},(_,i)=>'Plan '+(i+1)));options('region',stages.flatMap(v=>['Regret','Distribution error'].map(t=>v+' · '+t)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),q=n('lag'),m=r.metrics[d]
$('io').innerHTML=signals([['Goal values for positions 0–35',a.g]])+table(['Plan','Buttons','Signals','Position','Value'],a.x.map((x,t)=>[t+1,x.join(' → '),a.z[t].join(', '),a.y[t],F(a.val[t])]))+'<p>Measured forecasts for plan '+(q+1)+'. True position '+a.y[q]+'. Choices and regret apply to the menu.</p>'+table(['Method','Most likely position','Probability of truth','Choice','Regret'],names.map((s,j)=>{let p=a.p[q][j];return [s,p.indexOf(Math.max(...p)),F(p[a.y[q]]),1+a.pick[j],F(a.regret[j])]}))+'<details><summary>All 36 probabilities per forecast</summary>'+table(['Position',...names],a.g.map((_,t)=>[t,...a.p[q].map(p=>F(p[t]))]))+'</details>'+signals(a.mid[q].map((v,j)=>['Predicted signal '+(j+1)+' · truth '+a.z[q][j],v]))
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Lower error',...names],[['Mean',...avg(R.map(x=>x.metrics[Math.floor(i/2)].lower)).map(F)],...R.map((x,k)=>[k,...x.metrics[Math.floor(i/2)].lower.map(F)])])+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
