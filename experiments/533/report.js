const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
function chart(p,name){
const s=DATA.stats,max=Math.max(...s.cost[p])
return table(['Model','MSE','Saving','95% interval','Wins /12','Worst','World'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][j]||s.absolute[p][j],v=s.cost[p][j],unit=s.effects[p][j]?'%':' absolute';return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m)+unit,F(l)+' to '+F(h),n,F(w),u]:['base','—','—','—','—'])]}))
}

options('seed',DATA.rows.map(r=>'World '+r.seed))
options('sample',['Visit one','Visit two','First return','Second return','Largest excess error on return']);$('sample').value='2'
const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
function routes(e,labels){return '<details><summary>Each route’s actual messages</summary>'+table(['Route','Four weights','Latest input','Prediction'],labels.map((k,j)=>[k,V(e.axes[j]),picture('Input',e.input[j]),picture('Output',e.sent[j])]))+'</details>'}
function compare(p,i){
let s=DATA.stats,m=Math.max(...s.cost[p])
return table(['Method','MSE','Saved %','95% interval','Wins /12','Worst %','World'],K.map((k,j)=>{let [v,l,h,n,w,u]=s.effects[p][i][j],a=s.cost[p][j];return [k,'<meter max="'+m+'" value="'+a+'"></meter> '+F(a),...(j==M[i]?['selected','—','—','—','—']:[F(v),F(l)+' to '+F(h),n,F(w),u])]}))
}
const K=['Space','Error','Principal','Dual','Fast','Taught','Withdraw','Probe','Gray'],M=[0,1,2,5,6,7]
options('method',M.map(i=>K[i]))
options('sample',['Initial','New classes','Return','Largest excess over Fast']);$('sample').value='1'
options('phase',['All','Initial','New classes','Return','After initial']);$('phase').value='4'
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],p=+$('phase').value
$('io').innerHTML=gallery(e.x.map((v,i)=>picture(['Slow input '+(e.t-3),'Fast input '+e.t,'Actual '+(e.t+1)][i],v)).concat([picture('Held forecast',e.prior)]))+gallery(e.out.map((v,i)=>picture(K[i]+' '+F(e.cost[i]),v)))+routes(e,['Fast','Dual slow','Space slow','Error slow','Principal slow','Taught fast'])+gallery(e.probe.map((v,i)=>picture(['Probe previous','Probe current','Probe forecast'][i],v)))
$('stats').innerHTML=compare(p,+$('method').value)
$('diag').innerHTML=table(['Squared error','Flicker','Digit','Noise 1','Noise 2'],DATA.stats.components[p].map((v,j)=>[K[j],...v.map(F)]))
}
for(const id of ['seed','sample','phase','method'])$(id).onchange=draw
draw()
