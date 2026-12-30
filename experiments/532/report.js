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
const K=['Dual','Fast','Slow','Same','Variance','Shift','Gray']
options('sample',['Initial','New classes','Return','Largest excess over Fast']);$('sample').value='1'
options('phase',['All','Initial','New classes','Return','After initial']);$('phase').value='4'
function draw(){
let r=DATA.rows[$('seed').value],e=r.samples[$('sample').value],s=DATA.stats,p=+$('phase').value
$('io').innerHTML=gallery(e.x.map((v,i)=>picture(['Slow input '+(e.t-3),'Fast input '+e.t,'Actual '+(e.t+1)][i],v)))+gallery(e.out.map((v,i)=>picture(K[i]+' '+F(e.cost[i]),v)))+routes(e,['Fast','Slow','Same slow','Variance fast','Variance slow'])
$('stats').innerHTML=chart(p,'Dual')
$('diag').innerHTML=table(['Alignment','Flicker','Digit','Noise 1','Noise 2'],s.alignment[p].map((v,j)=>[['Fast','Slow','Variance fast','Variance slow'][j],...v.map(F)]))+table(['Squared error','Flicker','Digit','Noise 1','Noise 2'],s.components[p].map((v,j)=>[K[j],...v.map(F)]))
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
