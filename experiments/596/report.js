const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const phases=['Platform settled','Motor entry','Motors settled','Platform return · first block','Platform return · settled']
options('sample',['First forecast','Largest prediction error of main learner'])
options('event',phases);$('event').value='3'
options('metric',['Forecast error','Choice regret']);$('metric').value='1'
function inspect(e,names){
 const dot=(x,y)=>x.reduce((s,v,j)=>s+v*y[j],0),choice=x=>{let z=e.v.map(v=>dot(x,v));return z.indexOf(Math.max(...z))}
 const best=choice(e.target)
 return '<p>Measured tick '+e.t+' · true result '+V(e.target)+' · best direction '+(best+1)+'</p>'+table(['Method','Forecast','Chosen direction','Regret'],e.out.map((a,j)=>[names[j],V(a),choice(a)+1,F(dot(e.target,e.v[best])-dot(e.target,e.v[choice(a)]))]))+signals(e.x.map((x,j)=>['Input port '+(j+1),x]))+'<details><summary>All eight directions</summary>'+table(['Direction','Coordinates'],e.v.map((v,i)=>[i+1,V(v)]))+'</details>'
}
function listen(){for(let id of ['seed','sample','event','metric','reference'])$(id).onchange=draw;draw()}
const names=['Choose','Direct','Recursive','Cumulative','Fixed','Specialist','Displaced','Zero']
options('reference',['Choose','Specialist','Cumulative'])
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],e=r.samples[2*n('event')+n('sample')],p=2*n('event')+n('metric'),v=r.routes[Math.floor(e.t/512)]
let ports=['1+2','1+3','1+4','2+3','2+4','3+4'],desc=o=>ports[o>>1]+' at '+[1,6][o%2]
$('signals').innerHTML=inspect(e,names)+table(['Early model','Selected ports and delay','Actual','Forecast','Fixed','Specialist','Displaced input'],[0,1].map(j=>[j+1,desc(v.options[j]),desc(v.correct[j]),V(e.messages[j]),V(e.fixed[j]),V(e.special[j]),V(e.previous[j])]))+table(['Later candidate','Validation loss'],v.costs.map((x,j)=>[['Direct 2','Direct 18','Recursive 2','Recursive 18'][j]+(j===v.best?' · selected':''),F(x)]))+'<p>Retrieved blocks, oldest first. '+v.blocks.join(', ')+'. Same environment '+(100*v.share).toFixed(1)+'%.</p>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
