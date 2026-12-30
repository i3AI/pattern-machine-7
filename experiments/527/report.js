const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let cells=values.flat().map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
function examples(e){
return '<p>Frame '+e.t+' · measured inputs and outputs</p><div style="display:flex;flex-wrap:wrap">'+picture('Previous',e.prev)+picture('Input',e.x)+picture('Actual next',e.target)+'</div><div style="display:flex;flex-wrap:wrap">'+K.map((k,j)=>picture(k+' · '+F(e.cost[j]),e.out[j])).join('')+'</div>'
}
function chart(p,name){
const s=DATA.stats,max=Math.max(...s.cost[p])
return table(['Model','MSE','Saving','95% interval','Wins /12','Worst','World'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][j]||s.absolute[p][j],v=s.cost[p][j],unit=s.effects[p][j]?'%':' absolute';return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m)+unit,F(l)+' to '+F(h),n,F(w),u]:['base','—','—','—','—'])]}))
}
const K=['Replay','Awake','Local','Equal','Rigid','Closest']
options('seed',DATA.rows.map(r=>'World '+r.seed));options('sample',['Straight','Straight reveal','Turn','Turn reveal','Worst turn']);options('phase',['Straight hidden','Straight reveal','Straight visible','Straight clear','Turn hidden','Turn reveal','Turn visible','Turn clear','Pooled hidden','Pooled reveal','Pooled visible','Pooled clear']);$('sample').value='2';$('phase').value='8'
function draw(){
const r=DATA.rows[$('seed').value],a=r.samples[$('sample').value],p=+$('phase').value
$('io').innerHTML=examples({...a,prev:a.history[3],x:a.history[4]})+'<details><summary>Five inputs and prediction details at pixel '+a.pixel+'</summary><div style="display:flex;flex-wrap:wrap">'+a.history.map((v,i)=>picture('Frame '+(a.t-4+i),v)).join('')+'</div><p>Candidate brightness values '+V(a.alternatives)+'</p><p>Reliability inputs '+V(a.z)+'</p>'+table(['Receiver','Weights','Pixel forecast','Actual'],r.weights.map((v,i)=>[K[i],V(v),F(a.out[i].flat()[a.pixel]),F(a.target.flat()[a.pixel])]))+table(['Local filter','Nine coefficients'],r.bank.map((v,i)=>[i,V(v)]))+'</details>'
$('stats').innerHTML=chart(p,'Replay')
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
