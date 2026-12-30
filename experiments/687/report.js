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

const names=['Full','Static','Blind','Reversal','No return','No cue','Local','Slow','Half','Swapped','Table','Known']
const sets=['First · unseen','First · withdrawn later','Final · unseen','Final · withdrawn']
options('scene',sets);options('sample',['First group','Worst Full event in group']);options('lag',Array.from({length:8},(_,i)=>'Event '+(i+1)));options('region',sets.flatMap(v=>['all','first','later','strong conflicts','reversing','invariant','one-sided'].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),s=n('scene'),a=R[k].data[s].cases[n('sample')],i=n('region'),j=n('lag')
let plot='<svg role="img" aria-label="Forecast probability and actual outcome" viewBox="0 0 380 132" width="100%">'+[a.p[0],a.p[7],a.p[6]].map((v,l)=>'<polyline fill="none" stroke="'+['#008576','#b85c33','#7255bb'][l]+'" stroke-width="2" points="'+v.map((x,t)=>(15+t*50)+','+(116-100*x)).join(' ')+'"/>').join('')+a.y.map((y,t)=>'<circle cx="'+(15+t*50)+'" cy="'+(66-50*y)+'" r="'+(t===j?6:3)+'" fill="currentColor"/>').join('')+'</svg>'
$('io').innerHTML=plot+'<p>Measured probability of +1, from 0 to 1. Green shows Full, orange Slow and purple Local. Dots show outcomes, with the selected event enlarged.</p><p>Group '+a.i+', setting '+a.c+'. Earlier buttons and answers are available. The selected answer is hidden until after prediction.</p>'+table(['Event','Button','Light','Condition','Answer'],a.b.map((b,t)=>[t+1,b,a.l[t],a.h[t],a.y[t]]))+table(['Method','Rule +','If +','If −','Before light','Light only','Forecast +','Target'],names.map((v,l)=>{let r=l<6?l:l===11?6:0,b=a.state[r][j],m=a.match[r][j],u=a.minus[r][j],q=b*m+(1-b)*u;return [v,[6,10].includes(l)?'–':F(b),[6,10].includes(l)?'–':F(m),[6,10].includes(l)?'–':F(u),l===6?'–':F(l===10?a.tab[j]:q),l===7?'–':F(l===9?a.wrong[j]:a.p[6][j]),F(a.p[l][j]),+(a.y[j]>0)]}))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
