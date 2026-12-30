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

const names=['Gate','Local','Prior','Equal','Shift','Last','Pooled','Complete']
options('seed',Array.from({length:12},(_,i)=>'World '+i)); options('size',['4 rows','7 rows']);options('event',['Follows rule','Surprise']);options('sample',['First','Largest Gate harm vs Local','Largest Gate benefit vs Local'])
options('reference',['Gate','Local','Equal','Pooled','Complete']);options('subset',['All','Follows rule','Surprise']);options('metric',['Hidden loss','Misread fraction'])
function draw(){
let i=n('size'),r=DATA.rows[12*i+n('seed')],s=DATA.stats[i],e=r.samples[3*n('event')+n('sample')],v=e.actual.slice(0,14*r.height),p=2*n('subset')+n('metric')
$('signals').innerHTML='<p>Measured card '+e.t+' · rule expects '+e.expected+' · truth '+e.label+'. Black below the visible rows marks missing input. Extremes use hidden loss.</p>'+gallery([picture('Seen now',im(v.concat(e.out[0].map(()=>0)))),picture('Four back',im(e.old)),picture('Previous',im(e.previous)),picture('Early forecast',im(e.prior)),picture('Displaced forecast',im(e.shift)),picture('Truth',im(e.actual))])+'<p>Earlier code '+V(e.code)+' · Gate and Shift weights '+V(e.weights)+'</p>'+gallery(e.out.map((x,j)=>picture(names[j],im(v.concat(x)))))+table(['Method','Choice','Scores 0–9'],e.scores.map((a,j)=>[names[j],a.indexOf(Math.max(...a)),V(a)]))+table(['Selected world','Cards','Gate weight','Shift weight'],r.weights.map((w,j)=>[['All','Follows rule','Surprise'][j],r.counts[j],...w.map(F)]))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['seed','size','event','sample','reference','subset','metric'])$(id).onchange=draw
draw()
