const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].out[32].models),avg=a=>(a.reduce((x,y)=>x+y)/a.length).toFixed(4)
options('item',R.map(r=>r.seed));options('model',K);options('delay',[32,128,512]);$('delay').value='1';options('sample',[1,2,3,4])
function draw(){
 const r=R[$('item').value],k=K[$('model').value],d=r.out[[32,128,512][$('delay').value]],i=$('sample').value,p=d.models[k].pred[i],g=r.maps[k]||r.maps.individual,m=Math.max(...p)
 function map(heat){
 let svg='<svg role="img" aria-label="'+(heat?'Destination probabilities':'Learned groups')+'" viewBox="0 0 324 324" style="width:48%;max-width:420px"><g transform="translate(2 2)">'
 r.names.forEach((v,j)=>{const x=j%16*20,y=Math.floor(j/16)*20,c=heat?'hsl(209,75%,'+(98-75*Math.sqrt(p[v]/m))+'%)':'hsl('+(g[v]*137.508%360)+',52%,72%)'
 svg+='<rect x="'+x+'" y="'+y+'" width="20" height="20" fill="'+c+'"><title>Place '+v+', group '+g[v]+', probability '+p[v].toFixed(6)+'</title></rect>'
 if(v===d.start[i])svg+='<circle cx="'+(x+10)+'" cy="'+(y+10)+'" r="8" fill="white" stroke="black"/>'
 if(v===d.end[i])svg+='<path d="M'+(x+4)+' '+(y+4)+'l12 12m0 -12l-12 12" stroke="#e52c18" stroke-width="4"/>'
 })
 return svg+r.walls.map(([a,b])=>'<path d="M'+(a%16*20+(b-a===1?20:0))+' '+(Math.floor(a/16)*20+(b-a===1?0:20))+(b-a===1?'v20':'h20')+'" stroke="#19212a" stroke-width="3"/>').join('')+'<rect width="320" height="320" fill="none" stroke="black" stroke-width="3"/></g></svg>'
 }
 $('demo').innerHTML='<p>Place '+d.start[i]+' to place '+d.end[i]+' · '+(1+Math.max(...g))+' starting groups</p>'+map(false)+map(true)
 $('pairs').innerHTML=table(['Model','Most likely place','Actual place','Probability of actual place'],K.map(t=>{const q=d.models[t].pred[i];return [t,q.indexOf(Math.max(...q)),d.end[i],q[d.end[i]].toExponential(4)]}))
}
$('stats').innerHTML=['risk','loss'].map((a,i)=>'<h3>'+(i?'Observed':'Exact')+' loss in bits</h3>'+table(['Model','32 steps','128 steps','512 steps'],K.map(k=>[k,...[32,128,512].map(h=>avg(R.map(r=>r.out[h].models[k][a])))]))).join('')
for(const id of ['item','model','delay','sample'])$(id).onchange=draw
draw()
