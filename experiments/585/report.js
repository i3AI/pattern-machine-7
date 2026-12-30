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

options('seed',Array.from({length:12},(_,i)=>'World '+i)); options('size',['Handwriting','Sensors']);options('sample',['First','Largest excess loss vs reference baseline'])
options('metric',['Hidden pixel or sensor loss'])
function images(e){return gallery([picture('Visible now',im(e.actual.slice(0,56).concat(Array(140).fill(0)))),picture('Earlier reading',im(e.past[n('lag')])),picture('Actual',im(e.actual))])}
function show(e,x,l){return picture(l,im(e.actual.slice(0,56).concat(x)))}
function listen(){for(let id of ['seed','size','event','sample','reference','subset','metric','lag'])$(id).onchange=draw;draw()}
const windows=['First early','First late','Second early','Second late','Third early','Third late']
options('event',windows);options('subset',windows);$('event').value=$('subset').value='4'
options('lag',Array.from({length:13},(_,i)=>(i+1)+' ticks back'))

options('subset',windows.concat(['All late']));$('subset').value='6'
const names=['Joint','Direct','Unchecked','Stale','Foreign','Oracle','Peer','Pool','Code']
options('reference',['Joint','Oracle','Peer']);options('half',['First half','Second half'])
function draw(){
let i=n('size'),r=DATA.rows[12*i+n('seed')],s=DATA.stats[i],e=r.samples[2*n('event')+n('sample')],p=n('subset'),h=n('half'),w=new Set(r.split[h])
function mask(x){return x.slice(0,56).concat(x.slice(56).map((v,j)=>w.has(j)?v:0))}
$('signals').innerHTML='<p>Tick '+e.t+' · delay '+e.chosen+' (zero means silence). Extreme compares Joint with Direct. Only the selected trial is shown. Unseen positions in each output show predictions. Statistics average both trials.</p>'+images(e)+gallery([picture('Extra evidence with visible rows',im(mask(e.actual))),picture('Foreign witness with its top rows',im(mask(e.other)))])+table(['Current check','Previous','Foreign','Oracle'],[e.votes[h].map(x=>x?'Accept':'Reject')])+gallery(e.out.map((x,j)=>show(e,x.map((v,k)=>w.has(k)?e.actual[56+k]:v),names[j])))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
$('half').onchange=draw;listen()
