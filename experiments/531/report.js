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

const K=['Predictive','Mean','Random','High','Low','Frozen','Reset','Direct','Gray']
options('phase',['Visit 1','Visit 2','Visit 3','Visit 4','Opening 1','Opening 2','Opening 3','Opening 4','Both returns','Digit return','Wave return','Opening movies on return']);$('phase').value='8'
function draw(){
const r=DATA.rows[$('seed').value],e=r.samples[$('sample').value],p=+$('phase').value,s=DATA.stats
$('io').innerHTML='<p>Frame '+e.t+' · '+((Math.floor(e.t/192)+r.seed)%2?'waves':'digits')+'</p>'+gallery([picture('Previous',e.prev),picture('Current',e.x),picture('Actual next',e.target)])+gallery(K.map((k,i)=>picture(k+' '+F(e.cost[i]),e.out[i])))
$('ioExtra').innerHTML='<details><summary>Transmitted fields and predicted messages</summary>'+table(['Route','Weights','Input','Forecast'],e.axes.map((v,i)=>[K[i],V(v),picture('Sent',e.input[i]),picture('Predicted',e.sent[i])]))+'</details>'
$('stats').innerHTML=chart(p,'Predictive')
$('diag').innerHTML=table(['Model','Side accuracy','Alignment'],K.map((k,j)=>[k,(100*s.accuracy[p][j]).toFixed(2)+'%',j<7?F(s.alignment[p][j]):'—']))
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
