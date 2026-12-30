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
const names=['Act','One','Named','Fresh','First'],stages=["Machine","Motion","Machine return","Motion return"]
options('scene',stages);options('sample',['Example','Worst Act decision and worst Relay test']);options('lag',[1,2,3,4]);options('region',stages.flatMap(t=>['Regret','Immediate error','Distant error'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],l=n('scene'),a=r.data[l].cases[n('sample')],b=r.data[l].probe[n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Batch '+a.t+', decision '+a.j+'. Goal weights '+V(a.g)+'. Option '+(j+1)+' shown. Motion states differ because each learner chooses its own actions.</p>'+table(['Method','Input','Immediate forecast','True outcome','Choice','Regret'],names.map((s,k)=>[s,V(a.x[k][j]),V(a.p[k][j]),V(a.y[k][j]),a.pick[k]+1,F(a.loss[k])]))+'<h3>Independent test '+b.t+'</h3>'+signals([['Common input',b.x],['True immediate outcome',b.y],['True distant outcome',b.z]])+table(['Immediate learner','Forecast'],names.map((s,k)=>[s,V(b.p[k])]))+table(['Distant learner','Forecast'],['Relay','Direct','Short'].map((s,k)=>[s,V(b.upper[k])]))+'<h3>Memory trained after each chunk</h3>'+table(['Visit','Act memory numbers in time order'],stages.map((s,k)=>[s,r.slots.slice([0,32,64,72][k],[32,64,72,80][k]).map(v=>1+v[0]).join(' ')]))
let t=Math.floor(i/3),h=i%3===2,jj=2*t+i%3,v=R.map(x=>h?x.upper[t]:x.cost[jj]),labels=h?['Relay','Direct','Short']:names
$('scores').innerHTML=compare(avg(v),h?DATA.far[t]:DATA.stats[jj],labels)+table(['World',...labels],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
