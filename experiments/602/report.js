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


const names=['Region','Global','Gray','Motion','Pooled','Recent','Separate','Copy']
options('seed',Array.from({length:12},(_,i)=>'World '+i))
options('size',['Pure digits','Pure waves','Mixed digits','Mixed waves'])
$('size').value='3'
options('sample',['First','Worst Region relative to Pooled'])
options('reference',['Region','Separate','Pooled'])
function draw(){
let i=n('size'),e=DATA.rows[n('seed')].samples[2*i+n('sample')],s=DATA.stats[0]
$('signals').innerHTML='<p>Recorded triple '+e.t+'. Mixed examples use the start time of the paired visits.</p>'+gallery([picture('First',e.input[0]),picture('Second',e.input[1]),picture('True third',e.target),picture('Scoring mask',im(e.mask.map(Number)))])+gallery(e.out.map((x,h)=>picture(names[h],x)))+'<h3>Percentage of memories from the matching domain</h3>'+table(['Method','Upper left','Upper right','Lower left','Lower right'],names.slice(0,7).map((a,h)=>[a,...e.rate.map(v=>(100*v[h]).toFixed(2))]))
$('summary').innerHTML=compare(s.cost[i],s.effects[n('reference')][i],names)
}
for(let id of ['seed','size','sample','reference'])$(id).onchange=draw;draw()
