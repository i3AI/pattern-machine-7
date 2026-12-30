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
const K=['Preserve','Random','WholeFit','Current','Copy','Shift']
options('seed',DATA.rows.map(r=>'World '+r.seed));options('sample',['Unseen pair','Solo','Return','Setback on unseen pairs']);options('phase',['All unseen pairs','All solo','All returns']);options('age',['Frozen after six','Frozen after 24','Learning throughout']);$('age').value='1'
function draw(){
const a=Number($('age').value),s=DATA.rows[$('seed').value].samples[$('sample').value],e={...s,out:s.out[a],cost:s.cost[a]},p=3*Number($('phase').value)+a
$('io').innerHTML=examples(e)+'<details><summary>Nine weights in each learned filter</summary>'+[...e.maps[a],e.current].map((m,i)=>table([K[i],'Filter weights in shift order'],m.map((v,j)=>[j,V(v)]))).join('')+'</details>'
$('stats').innerHTML=chart(p,'Preserve')+table(['Library','Mean distance to ideal motion filters'],DATA.stats.distance[p].map((v,i)=>[K[i],F(v)]))
}
for(const id of ['seed','sample','phase','age'])$(id).onchange=draw
draw()
