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
const names=['Repeat','Compose','Flat','Raw','Swap','Frozen','Given']
const stages=['Coupled','Ordinary'].flatMap(a=>['Before','4 blocks','32 blocks'].flatMap(b=>['Changed setting','Stable setting'].map(c=>a+' · '+b+' · '+c)))
options('scene',stages);options('sample',['First menu','Highest Repeat regret']);options('lag',Array.from({length:8},(_,i)=>'Plan '+(i+1)));options('region',stages.flatMap(v=>['Regret','Distribution error'].map(t=>v+' · '+t)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),q=n('lag'),m=r.metrics[d]
$('io').innerHTML=signals([['Value of each dial position, from 0 to 5',a.g]])+table(['Plan','Button sequence','True position','Value'],a.x.map((x,t)=>[t+1,x.join(' → '),a.y[t],F(a.g[a.y[t]])]))+'<p>Predicted probabilities for plan '+(q+1)+'. Its true position was '+a.y[q]+'. The final two columns refer to the whole menu.</p>'+table(['Method',0,1,2,3,4,5,'Chosen plan','Regret'],names.map((s,j)=>[s,...a.p[q][j].map(F),1+a.pick[j],F(a.regret[j])]))+'<details open><summary>How Repeat built this prediction</summary>'+table(['Input',0,1,2,3,4,5,'True effect'],[...a.single[q].map((v,j)=>['Button '+a.x[q][j],...v.map(F),a.effect[q][j]]),...a.mid[q].map((v,j)=>['Pair '+(j+1),...v.map(F),a.z[q][j]])])+'</details><p>Single error '+F(m.single)+'. Pair error '+F(m.pair)+'.</p>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))+'<h3>Distribution error by plan type</h3>'+table(['Plans','Count',...names],['Contains a changed button','No changed button'].flatMap((name,j)=>{let t=R.map(x=>x.metrics[Math.floor(i/2)].subsets[j]).filter(Boolean);return t.length?[[name,t.reduce((s,w)=>s+w.n,0),...avg(t.map(w=>w.mse)).map(F)]]:[]}))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
