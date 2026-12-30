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
function listen(){for(let id of ['seed','size','sample','event','metric','reference'])$(id).onchange=draw;draw()}
const names=['Combine','Input','Outcome','Last','Pooled','Specialist','Zero']
options('size',['Native','Matched']);$('size').value='1'
options('event',['First skill','Second skill','Return before check','Return after check','Final return']);$('event').value='3'
options('reference',['Combine','Specialist','Last'])
function draw(){
let i=n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],e=r.samples[2*n('event')+n('sample')],p=2*n('event')+n('metric'),q=r.log[Math.floor(e.t/512)]
$('signals').innerHTML=inspect(e,names)+'<p>At entry, input suggests circuit '+(q.inp+1)+' and the previous assignment is '+(q.last+1)+'. Evidence selects circuit '+(q.winner+1)+' after 128 ticks.</p>'+table(['Circuit','Path and delay','Issued forecast','Error during check'],e.issued.map((a,j)=>[j+1,['Direct 2','Direct 18','Recursive 2','Recursive 18'][q.paths[j]]||'Not fitted',V(a),q.before[j]==null?'Unavailable':F(q.before[j])]))+'<details><summary>Earlier predictions within each circuit</summary>'+table(['Reader','First forecast','Second forecast'],e.messages.map((a,j)=>[['First','Second','Pooled','Specialist'][j],...a.map(V)]))+'</details>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
