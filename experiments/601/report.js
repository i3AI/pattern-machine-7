const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}

const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
const im=x=>Array.from({length:14},(_,i)=>x.slice(14*i,14*i+14))
const n=id=>+$(id).value
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}


const names=['Upper','Local','Raw','Shift','Motion','Random','Copy','Separate','Best']
options('seed',Array.from({length:12},(_,i)=>'World '+i))
options('size',['Digit return 1','Wave return 1','Digit return 2','Wave return 2'])
options('sample',['First','Worst Upper relative to Motion'])
options('event',names)
options('period',['Digits','Waves','Digits at onset','Waves at onset'])
options('reference',['Upper','Separate','Best'])
options('metric',['Pixel error','Decision regret','Before checks'])
function draw(){
let e=DATA.rows[n('seed')].samples[2*n('size')+n('sample')],j=n('event'),i=n('period'),p=n('metric'),s=DATA.stats[0],v=e.scores[j],a=Math.min(...v),d=Math.max(...v)-a||1
$('signals').innerHTML='<p>Recorded triple '+e.t+'. Priority scaled dark to light within this frame. White marks requests and gray marks random checks. Random has no ranking. Correct pattern '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+gallery([picture('First',e.input[0]),picture('Second',e.input[1]),picture('True third',e.target),picture('Fine',e.before[0]),picture('Separate forecast',e.before[1]),picture(names[j]+' priority',im(v.map(x=>(x-a)/d))),picture('Locations',im(v.map((x,h)=>e.take[j].includes(h)?1:e.audit.includes(h)?.45:0))),picture('Actual Fine error',im(e.scores[8].map(x=>x/(Math.max(...e.scores[8])||1))))])+gallery(e.out.map((x,h)=>picture(names[h]+' · pattern '+(1+e.action[h]),x)))
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','size','sample','event','period','reference','metric'])$(id).onchange=draw;draw()
