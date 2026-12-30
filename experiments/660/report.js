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
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}
function dots(group,marked,h){
return '<svg role="img" aria-label="Measured groups and selected sites" viewBox="0 0 640 '+(20*Math.ceil(group.length/32))+'" width="100%" style="max-width:640px">'+group.map((v,j)=>'<circle cx="'+(10+20*(j%32))+'" cy="'+(10+20*Math.floor(j/32))+'" r="7" fill="'+['#269275','#e67722','#8261be','#13b6de','#c24b60','#938264','#3452ae','#969e1a'][v]+'" stroke="'+(j==h?'yellow':marked[j]?'#132442':'none')+'" stroke-width="3"><title>Site '+j+' · group '+v+'</title></circle>').join('')+'</svg>'
}


const names=['Live','Frozen','Linear','Paired','Random'],hs=['Code','Handwriting'],ph=['Late','First 96','Late second visit']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4']);options('sample',['First step','Worst Live excess']);options('lag',['First 96','Later control']);$('lag').value='1'
options('region',['Excess','Paid'].flatMap(l=>ph.flatMap(p=>hs.map(h=>h+' · '+p+' · '+l))))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),h=n('lag'),ix=4*s+2*h+n('sample'),a=r.samples[ix],i=n('region'),ans=DATA.truth[k][ix]
function loss(y){return y.reduce((sum,v,l)=>sum+(v-a.goal[l])**2,0)/4}
$('io').innerHTML='<p>'+hs[(k+s)%2]+' · step '+a.t+'. Advances for commands 0, 1 and 2 were '+a.cmd.join(', ')+'. Each chart scales to its largest magnitude. Green indicates positive and orange negative.</p>'+signals([['Current A',a.x[0]],['Goal for C',a.goal],['Live expects C',a.pred[0][a.act[0]]],['Actual C',a.target[0][a.act[0]]]])+table(['Policy','Position','A input','Chosen command','Predicted C','Actual C','Paid','Excess'],names.map((v,j)=>{let b=a.act[j],z=a.target[j][b];return [v,a.pos[j],V(a.x[j]),b,j==4?'—':V(a.pred[j][b]),V(z),F(loss(z)),F(loss(z)-Math.min(...a.target[j].map(loss)))]}))+'<details><summary>Every command and intermediate prediction</summary>'+table(['Policy','Command','Predicted A','Actual A','Predicted B','Actual B','Predicted C','Actual C'],names.flatMap((v,j)=>[0,1,2].map(b=>[v,b,j==4?'—':V(a.y[j][b]),V(ans[j][b].map(z=>z[0])),j>=3?'—':V(a.b[j][b].slice(1,5)),V(ans[j][b].map(z=>z[1])),j==4?'—':V(a.pred[j][b]),V(a.target[j][b])])))+'</details>'
let values=R.map(x=>x.cost[i])
let e=R.flatMap(x=>x.edges.filter((v,j)=>(x.k+j)%2==i%2))
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Live link','Prediction error','Historical mean error'],['Before · A to B','Before · B to C','After · A to B','After · B to C'].map((v,j)=>{let a=avg(e.map(q=>q[j>>1][j%2]));return [v,F(a[0]/a[2]),F(a[1]/a[2])]}))+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
