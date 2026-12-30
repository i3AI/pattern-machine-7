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
const actions=a=>a.map((v,j)=>v?(v>0?'+':'−')+(j+1):'').filter(Boolean).join(' ')
function combine(a,m){return m[0].map((row,i)=>row.map((v,j)=>a.reduce((s,w,b)=>s+w*m[b][i][j],0)))}
const tint=(x,g)=>x.map(row=>row.map(v=>Math.max(0,Math.min(1,.5+g*v))))
const add=(x,y)=>x.map((r,i)=>r.map((v,j)=>v+y[i][j]))
function details(e){
return gallery([picture('Current frame '+e.t,e.x),picture('Request',tint(e.goal,24)),picture('Future without press',e.actual)])+table(['Method','Press','Predicted change','True change','Actual future','Improvement'],e.choices.map((a,j)=>{let y=combine(a,e.maps[5]);return [K[j]||'Best',actions(a),picture('Predicted',tint(combine(a,e.maps[j]),3)),picture('Measured',tint(y,3)),picture('Result',add(e.actual,y)),F(e.scores[j])]}))
}
const K=['Residual','Change','Shuffle','Reset','Wrong','Best']
options('sample',['First switch +1','First switch +3','Last switch +1','Last switch +3','Highest Residual regret']);$('sample').value='3'
options('phase',['All +1','All +3','First +1','First +3','Later +1','Later +3']);$('phase').value='1'
options('method',['Residual','Change']);$('method').value='1'
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],s=DATA.stats,p=+$('phase').value,m=+$('method').value
$('io').innerHTML='<p>Delay '+(1+2*e.i)+' · request '+(e.l+1)+'</p>'+details(e)
$('vis').innerHTML=gallery([picture('Previous',e.prev),picture('Current',e.x),picture('Continuing forecast',e.prior[0]),picture('Fresh forecast',e.prior[1]),picture('Unpressed target',e.actual)])+table(['Earlier check','Previous','Current','Forecast','Target'],e.visual.map((v,i)=>[['Continuing','Fresh','Clean'][i],...e.visinput[+(i===2)].map(x=>picture('Observed',x)),picture('Forecast',v),picture('Target',e.observed[i])]))
$('stats').innerHTML=table(['Model','Regret','Difference','95% interval','Wins','Worst','World'],[...K.slice(0,5),'Passive'].map((k,i)=>{let [a,l,h,n,w,u]=s.effects[p][m][i];return [k,F(s.cost[p][i]),...(i==m?['selected','—','—','—','—']:[F(a),F(l)+' to '+F(h),n,F(w),u])]}))
$('ret').innerHTML=table(['Return','Continuing','Fresh','Clean'],s.vision.map((v,i)=>[i?'Waves':'Digits',...v.map(F)]))
}
for(let id of ['seed','sample','phase','method'])$(id).onchange=draw
draw()
