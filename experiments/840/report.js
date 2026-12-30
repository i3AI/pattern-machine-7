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
const names=["Prior","Visible","Pooled","Stale","Fast","Local"],phases=["Ink · individual readings","Ink · means of missing readings","Code · individual readings","Code · means of missing readings","Prose · individual readings","Prose · means of missing readings"]
options('scene',phases);options('sample',['First','Worst for Prior']);options('lag',names);options('region',phases)
function grid(x,mask,only){
return '<svg width="154" viewBox="0 0 120 160" role="img" aria-label="Sixteen frames of twelve readings">'+x.flat().map((u,h)=>'<rect x="'+h%12*10+'" y="'+Math.floor(h/12)*10+'" width="9" height="9" fill="'+(u<0?'#d6ac61':only&&!mask.flat()[h]?'#eeeeec':'#105567')+'" opacity="'+(u<0||only&&!mask.flat()[h]?1:.06+.94*u)+'"/>').join('')+'</svg>'}
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],u=a.mask
$('io').innerHTML='<p>Block '+(a.i+1)+' · '+names[j]+'. Gold indicates unavailable inputs. Gray positions are excluded from scoring. Darker teal indicates larger values.</p>'+table(['Visible input','Estimated','Actual'],[[grid(a.x,u,false),grid(p,u,true),grid(a.truth,u,true)]])+table(['Position','Hidden count','Predicted mean','Actual mean'],a.mean.map((x,h)=>{let c=u.filter(z=>z[h]).length;return [h+1,c,c?F(a.estimate[j][h]):'–',c?F(x):'–']}))+'<details><summary>Inputs and measured predictions</summary>'+signals([['Earlier averages centered at zero',a.past[0]],['Previous averages',a.past[1]],['Advance forecast',a.prior]])+table(['Frame','Visible readings','Original fast forecast'],a.x.map((z,h)=>[h+1,z.map(b=>b<0?'–':b.toFixed(2)).join(' '),V(a.pred[4][h])]))+table(['Frame','Position','Estimate','Actual'],u.flatMap((z,h)=>z.flatMap((b,l)=>b?[[h+1,l+1,F(p[h][l]),F(a.truth[h][l])]]:[])))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
