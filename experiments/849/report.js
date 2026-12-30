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
const names=["Later","Local","Global","Cooccur","Fixed","Given","Neutral"],phases=["12 · New mixture · next","12 · New mixture · three steps","12 · Changed early · next","12 · Changed early · three steps","12 · Changed late · next","12 · Changed late · three steps","12 · Return early · next","12 · Return early · three steps","12 · Return late · next","12 · Return late · three steps","12 · One rule · next","12 · One rule · three steps","48 · New mixture · next","48 · New mixture · three steps","48 · Changed early · next","48 · Changed early · three steps","48 · Changed late · next","48 · Changed late · three steps","48 · Return early · next","48 · Return early · three steps","48 · Return late · next","48 · Return late · three steps","48 · One rule · next","48 · One rule · three steps"]
options('scene',phases);options('sample',['First','Worst for Later']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Episode '+(a.i+1)+'. Five frames in order, one or four rows per frame. Gold marks missing readings. Teal means one and white zero.</p><svg width="260" viewBox="0 0 240 '+(a.x[0].length/12*100)+'">'+a.x.flat().map((u,h)=>'<rect x="'+h%12*20+'" y="'+Math.floor(h/12)*20+'" width="18" height="18" fill="'+(u<0?'#d6ac61':u?'#14665e':'white')+'" stroke="#aaa"/>').join('')+'</svg>'+signals([['Local evidence',a.e],['Predicted probability',p],['Actual',a.truth]])+table(['Position','Combined evidence','Actual group','Estimate','Answer'],p.map((y,h)=>[h+1,j<6?F(a.s[j][h]):'–',a.groups[h],F(y),a.truth[h]]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
