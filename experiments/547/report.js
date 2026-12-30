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
const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}


const labels=['Learned','Opposite','Recent','Half','Local','Copy','Constant','Motion']
options('branch',['Frozen +1','Frozen +3','Live +1','Live +3'])
options('sample',['Four sources','Twelve sources','Largest excess error vs Local'])
options('phase',['Combined','Digits','Waves','Four sources','Twelve sources'])
function draw(){
 const b=+$('branch').value,e=DATA.rows[+$('seed').value].samples[3*b+(+$('sample').value)]
 $('gallery').innerHTML='<p>Recorded frame '+e.t+'. Copy shows the current input.</p>'+gallery([picture('Previous',e.x[0]),...labels.map((l,i)=>picture(l,e.out[i])),picture('Target',e.target)])
 $('signals').innerHTML='<p>Measured inputs and returned weights by quadrant. The three inputs are mean squared errors for Local and Copy and mean squared frame change.</p>'+table(['Signal','Top left','Top right','Bottom left','Bottom right'],[...e.z,...e.g].map((v,i)=>[['Local error','Copy error','Change',...labels][i],...v.map(F)]))
 $('summary').innerHTML=stats(DATA.stats,5*b+(+$('phase').value),labels)
}
for(let id of ['branch','sample','phase','seed'])$(id).onchange=draw
draw()
