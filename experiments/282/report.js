const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].models)
options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6,7,8]);options('model',K)
function draw(){
 const r=R[$('item').value],e=r.samples[$('sample').value],m=e.models[K[$('model').value]]
 function map(g){
 const pos=v=>{let j=r.names.indexOf(v);return [j%16*20+10,Math.floor(j/16)*20+10]}
 let svg='<svg role="img" aria-label="Route over '+new Set(g).size+' regions" style="width:48%;max-width:420px" viewBox="-2 -2 324 324">'
 r.names.forEach((v,j)=>{svg+='<rect x="'+j%16*20+'" y="'+Math.floor(j/16)*20+'" width="20" height="20" fill="hsl('+(g[v]*137.508%360)+',50%,79%)"><title>Place '+v+', region '+g[v]+'</title></rect>'})
 svg+=r.walls.map(([a,b])=>'<path d="M'+(a%16*20+(b-a===1?20:0))+' '+(Math.floor(a/16)*20+(b-a===1?0:20))+(b-a===1?'v20':'h20')+'" stroke="#19212a" stroke-width="3"/>').join('')
 return svg+'<polyline points="'+m.route.map(v=>pos(v).join(',')).join(' ')+'" stroke="#173c87" fill="none" stroke-width="4"/>'+[e.s,e.t].map((v,i)=>'<circle cx="'+pos(v)[0]+'" cy="'+pos(v)[1]+'" r="7" stroke="black" fill="'+(i?'#e33':'white')+'"/>').join('')+'</svg>'
 }
 $('demo').innerHTML='<p>Place '+e.s+' to '+e.t+' · Shortest possible distance '+e.actual+' moves</p>'+map(r.first)+map(r.large)
 $('pairs').innerHTML=table(['Planner','Moves','Query checks','Actual sequence of places'],K.map(k=>{let a=e.models[k];return [k,a.route.length-1,a.work,a.route.join(' → ')]}))
}
$('stats').innerHTML=table(['Planner','Build','256 trips','Total','Extra entries','Pointers'],K.map(k=>[k,...['setup','query','total','extra','pointers'].map(j=>(R.reduce((s,r)=>s+r.models[k][j],0)/20).toFixed(1))]))
for(const id of ['item','sample','model'])$(id).onchange=draw
draw()
