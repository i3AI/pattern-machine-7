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
const names=['Carry','Ignore','Reset','Replay','Pool','Frozen','Local']
options('scene',["Image before code return","Code return","Code before image return","Image return"]);options('sample',['First','Largest missing error for Repeat']);options('lag',names);options('region',["Image before code return · Missing","Image before code return · Next four","Image before code return · Full input · next tick","Code return · Missing","Code return · Next four","Code return · Full input · next tick","Code before image return · Missing","Code before image return · Next four","Code before image return · Full input · next tick","Image return · Missing","Image return · Next four","Image return · Full input · next tick"])
function grid(a,mask){
return '<svg viewBox="0 0 160 '+Math.ceil(a.length/8)*20+'" width="160" role="img" aria-label="Eight channels per row">'+a.map((x,j)=>{let k=Math.floor(j/8),v=Math.max(0,Math.min(255,Math.round((x+.5)*255))),hide=mask&&!mask[k];return '<rect x="'+20*(j%8)+'" y="'+20*k+'" width="19" height="19" fill="'+(hide?'#bf6537':'rgb('+[v,v,v].join(',')+')')+'"><title>'+(hide?'hidden':F(x))+'</title></rect>'}).join('')+'</svg>'}
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
let y=a.y,p=a.p[j],cur=y.slice(0,32),filled=cur.map((v,k)=>a.mask[Math.floor(k/8)]?v:p[k])
$('io').innerHTML='<p>Chunk '+a.t+', group '+a.j+'. Orange rows are hidden. White means +0.5 and black means −0.5. Images show measured data and predictions clipped for display. Numbers retain the original scale.</p>'+table(['Last 16 ticks','Input','Completed by '+names[j],'True group','Predicted future','True future'],[[grid(a.past.flat().slice(-128)),grid(cur,a.mask),grid(filled),grid(cur),grid(p.slice(32,64)),grid(y.slice(32,64))]])+'<p>Centered expected message for '+names[j]+' · '+(a.inputs[j].length?V(a.inputs[j]):'none')+'</p>'+table(['Question','Prediction','Target'],Array.from({length:9},(_,k)=>[k<4?(a.mask[k]?'Visible':'Missing')+' '+(k+1):k<8?'Future '+(k-3):'Next with full input',k<4&&a.mask[k]?'supplied':V(p.slice(8*k,8*k+8)),V(y.slice(8*k,8*k+8))]))+'<details><summary>Earlier readings</summary>'+a.past.map(x=>'<p>'+V(x)+'</p>').join('')+'</details>'
$('io').innerHTML+='<h3>Missing-reading error by visit · '+names[j]+'</h3>'+bars(r.loss[Math.floor(n('scene')/2)].map(e=>e[0][j]))+'<p>Visits 2–44. The first source returns at visit 33.</p>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Slice',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
