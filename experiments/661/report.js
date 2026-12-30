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


const names=['Replay','Current','Frozen','Surprise','Fixed','Raw','Flat','Full'],hs=['Code','Handwriting']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4']);options('sample',['First scored','Worst joint excess']);options('lag',['A','B','Joint']);$('lag').value='2'
options('region',['After B · Code','After B · Handwriting','Before B · Code','Before B · Handwriting'].flatMap(p=>['Error A','Error B','Error together','Excess A','Excess B','Excess joint'].map(v=>p+' · '+v)));$('region').value='5'
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),a=r.samples[2*s+n('sample')],h=n('lag'),i=n('region')
let plot='<svg viewBox="0 0 512 196" width="100%" role="img" aria-label="Selected sensory predictions by command and coordinate">'+r.trace.map((v,j)=>v[0].map(p=>'<rect x="'+4*j+'" y="'+4*p+'" width="4" height="4" fill="'+(r.perm[p%16]<8?'#008273':'#b55d22')+'"/>').join('')).join('')+'<path d="M256 0v195" stroke="#253054" stroke-width="2"/></svg>'
let cost=[0,1,2].map(b=>a.goal.reduce((u,v,l)=>u+(h==2||h==l?(a.y[l][b]-v)**2:0),0)/(h==2?2:1))
$('io').innerHTML='<p>Measured choices of six forecasts from 48 possibilities. Time moves right, with B replacing A halfway. Green indicates a forecast about the first tape, orange the second.</p>'+plot+'<p>'+hs[(s+k)%2]+' · step '+a.t+' · movements for commands 0, 1 and 2 were '+r.cmd.join(', ')+'. Practice used command '+a.a+'. Goals A and B were '+V(a.goal)+'.</p>'+signals([['Input in presented order',a.x.slice(1)],['Replay message',a.msg[0].slice(1)]])+table(['Model','Predicted A for 0, 1, 2','Predicted B for 0, 1, 2','Choice','Excess'],[['Truth',V(a.y[0]),V(a.y[1]),cost.indexOf(Math.min(...cost)),0],...names.map((v,j)=>[v,V(a.pred[j][0]),V(a.pred[j][1]),a.choice[j][h],F(cost[a.choice[j][h]]-Math.min(...cost))])])+'<details><summary>Shared messages and actual next input</summary>'+table(['Method','Message without constant'],names.map((v,j)=>[v,V(a.msg[j].slice(1))]))+signals([['Predicted for practiced command',a.next[a.a]],['Actual after movement',a.actual]])+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
