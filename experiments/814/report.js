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
const names=["Repeat","PCA","Shuffle","Local","Single","Dense"],phases=["3 × 3 tile · pixel error","3 × 3 tile · row regret","6 × 6 quadrant · pixel error","6 × 6 quadrant · row regret"]
function mosaic(im,hide){
return '<svg viewBox="0 0 '+im.length+' '+im.length+'" width="175" role="img" aria-label="Pixel intensity map">'+im.flatMap((row,r)=>row.map((v,c)=>'<rect x="'+c+'" y="'+r+'" width="1" height="1" fill="'+(hide&&hide(r,c)?'#f79b64':'rgb('+Array(3).fill(Math.round(255*(1-Math.max(0,Math.min(v,1))))).join(',')+')')+'"/>')).join('')+'</svg>'
}
options('scene',phases);options('sample',['First','Largest loss for Repeat']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],w=p.length,g=w==6?a.j:Math.floor(a.j/4),y=6*Math.floor(g/2)+(w==6?0:3*Math.floor(a.j%4/2)),x=6*(g%2)+(w==6?0:3*(a.j%2))
$('io').innerHTML='<p>Digit '+(a.i+1)+' · input with missing region in orange, '+names[j]+' forecast and correct patch. Images clip to the visible range. The table gives raw values.</p>'+mosaic(a.image,(r,c)=>r>=y&&r<y+w&&c>=x&&c<x+w)+mosaic(p)+mosaic(a.truth)+table(['Row','Predicted','Actual'],p.map((q,l)=>[l+1,V(q),V(a.truth[l])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
