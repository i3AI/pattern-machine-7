const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('event',['Initial direct','Initial joint','Direct first 18','Direct before update','Direct late','Joint first 18','Joint before update','Joint late']);$('event').value='6'
options('sample',['First','Worst Live choice']);options('reference',['Live','Context','Pooled'])
const names=['Live','Stay','Pooled','Context','First','Ideal']
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],p=n('event'),e=r.samples[2*p+n('sample')],q=n('pair')
let i=e.t,j=r.route[i]
$('signals').innerHTML='<p>Tick '+i+' · Live used circuit '+(j+1)+' · goal '+V(e.goal)+' · true result for inspected option '+V(e.actual[q])+'</p>'+table(['Method','Forecast for inspected option','Chosen option','Actual outcome','Excess loss'],names.map((l,a)=>[l,a<4?V(e.preds[a][q]):a===4?'None':V(e.actual[q]),e.choices[a]+1,V(e.actual[e.choices[a]]),F(e.regret[a])]))+signals(e.x[q].map((x,b)=>['Input '+(b+1),x]))+table(['Circuit','Early forecast A','Early forecast B','Later forecast'],e.circuits.map((a,b)=>[['First slot','Second slot','Pooled'][b],...e.messages[b][q].map(V),V(a[q])]))+'<p>Zero means no fit yet for an empty slot.</p>'
$('summary').innerHTML=compare(s.cost[p].slice(0,6),s.effects[n('reference')][p].slice(0,6),names)
}
options('pair',Array.from({length:16},(_,i)=>'Option '+(i+1)));for(let id of ['event','sample','seed','reference','pair'])$(id).onchange=draw;draw()

