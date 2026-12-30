const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}


const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
options('seed',DATA.rows.map(r=>'World '+r.seed))
options('domain',['Digits','Waves'])
const n=id=>+$(id).value

const names=['Predictive','Variance','Means','Shift','Flat','Copy']
options('sample',['One source','Four sources','Twelve sources','Worst Predictive excess over Means'])
options('method',names.slice(0,4));options('phase',['One','Four','Twelve','Both returns']);$('phase').value='3'
options('measure',['Brightness','Neighbor difference']);options('base',['Predictive','Variance','Means','Flat']);$('base').value='2'
function draw(){
 let j=n('domain'),e=DATA.rows[n('seed')].samples[4*j+n('sample')],k=n('method'),p=8*j+2*n('phase')+n('measure'),s=DATA.stats
 const image=(l,x)=>picture(l,x.map(a=>a.map(v=>Math.max(0,Math.min(1,v)))))
 function view(a){return n('measure')?a.map(row=>row.map((v,i)=>.5+v-row[(i+1)%7])):a}
 $('signals').innerHTML='<p>Measured inputs through frame '+e.t+'. The local forecast shows the central output for each patch.</p>'+gallery([...e.x.map((v,i)=>image('Input '+(e.t-3+i),v)),image('Local +1',e.local.map(a=>a.map(v=>v[0]))),image('Local target',e.localtarget)])+'<p>Two transmitted coordinates. Gray means zero. Display brightness is clipped for signed values.</p>'+gallery(e.msg.flatMap((a,i)=>[0,1].map(l=>image('Frame '+(e.t-2+2*i)+' · '+(l+1),a[k].map(r=>r.map(v=>.5+v[l]))))))+'<p>Measured outputs at frame '+(e.t+4)+'. In difference mode gray means equal neighbors.</p>'+gallery([...e.out.map((a,i)=>image(names[i],view(a))),image('Target',view(e.target)),image('Full actual frame',e.full)])
 let ref=[0,1,2,4][n('base')],order=[ref,...names.map((_,i)=>i).filter(i=>i!==ref)]
 $('summary').innerHTML=stats({cost:[order.map(i=>s.cost[p][i])],effects:[order.map(i=>s[['effects','variance','means','flat'][n('base')]][p][i])]},0,order.map(i=>names[i]))
}
for(let id of ['seed','domain','sample','phase','method','base','measure'])$(id).onchange=draw
draw()
