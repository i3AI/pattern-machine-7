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
const names=["Group","Independent","Global","Shift","Ridge","Oracle"],phases=["New combinations · Brightness","New combinations · Alignment","New combinations · Next bit","Return · Brightness","Return · Alignment","Return · Next bit"]
options('scene',['1 + 2','1 + 3','2 + 3','1 + 4','2 + 4','3 + 4','Neither pair'].flatMap(x=>[x+' · Brightness',x+' · Alignment']));options('sample',['First job','Worst for first method']);options('lag',names);options('region',phases)
const key=i=>'ABCDEFGHIJKLM'[i],xy=p=>p.map(x=>x+1).join(', ')
function plot(a,j){
 let dots=a.y[j],g=a.goal
 let lo=Math.min(-1,...dots.flat())-1,hi=Math.max(8,...dots.flat())+1,size=hi-lo
 return '<svg width="320" viewBox="'+[lo,lo,size,size].join(' ')+'" role="img" aria-label="Actual landing points and requested positions"><rect x="-.5" y="-.5" width="8" height="8" fill="#e2edec" stroke="#547674" stroke-width=".06"/>'+Array.from({length:64},(_,i)=>'<circle cx="'+(i%8)+'" cy="'+Math.floor(i/8)+'" r=".05" fill="#829f9e"/>').join('')+dots.map(([y,x],i)=>{let [r,c]=g[i],color=['#00816d','#cf5b22'][i];return '<g stroke="'+color+'" stroke-width=".1" fill="none"><line stroke-dasharray=".14 .12" x1="'+x+'" y1="'+y+'" x2="'+c+'" y2="'+r+'"/><circle cx="'+c+'" cy="'+r+'" r=".38"/><circle cx="'+x+'" cy="'+y+'" r=".16" fill="'+color+'"/></g>'}).join('')+'</svg>'
}
function draw(){let r=R[n('seed')],a=r.data[n('scene')][n('sample')],j=n('lag'),i=n('region'),v=R.map(x=>x.cost[i]); if(a.plans){$('io').innerHTML='<p>Job '+(a.t+1)+' · '+names[j]+' · actual outcome in camera coordinates. Rings are goals and solid dots are landings. Teal marks the first sensor and orange the second.</p>'+plot(a,j)+table(['Final sensor','Requested initial sensor','Goal row, column','Landed row, column'],a.final.map((f,i)=>[f+1,a.target[i]+1,xy(a.goal[i]),xy(a.y[j][i])]))+table(['Step','Available buttons','Chosen'],a.options.map((p,i)=>[i+1,p.map(key).join(' '),key(a.plans[j][i])]))+table(['Method','Generated route','Predicted miss','Measured miss'],names.map((m,i)=>[m,a.plans[i].map(key).join(' '),F(a.pred[i]),F(a.loss[i])]))+'<p>All methods receive the same goal.</p>'
}else{let best=x=>x.indexOf(Math.max(...x)),p=a.pred[j]
$('io').innerHTML='<p>Sheet '+(a.t+1)+' · target channel '+(a.q+1)+' · '+names[j]+'</p>'+table(['Inspected channel','Reading'],a.a[j].map((c,k)=>[1+c,F(a.x[j][k])]))+signals([['Forecasts',p],['Actual endpoints',a.true]])+'<p>Charts scale independently.</p>'+table(['Plan','Expected source','Prediction','Actual','Decision'],a.p.map((w,k)=>[w.map(x=>'ABCDEFGHIJKLM'[x]).join(' '),a.src[j][k]<0?'Unavailable':1+a.src[j][k],F(p[k]),F(a.true[k]),k==best(p)?'Chosen':'—']))
}
let c=r.contexts[Math.floor(n('scene')/2)]
$('io').innerHTML+='<h3>Measured exchange · '+names[j]+'</h3><p>Each row below shows a separate direction of prediction. Clock histories guide the slides. Slide votes and one current bit guide each next bit. A plus means reverse or alternate, a minus means keep or repeat. Zero is a tie.</p>'+table(['Slide','Vote sent to clocks','Prediction from clocks','True direction'],c.keys.map((k,l)=>[key(k),c.v[l],c.H[j][l]?'Reverse':'Keep',c.on[l]?'Reverse':'Keep']))+table(['Clock','History sent to slides','Vote','Current','Predicted next','Actual next'],c.bits.map((b,l)=>[l+1,b.slice(0,9).join(''),c.v[8+l],b[8],c.forecast[j][l],b[9]]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
