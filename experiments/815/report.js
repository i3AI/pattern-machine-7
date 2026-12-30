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
const names=["Predict","PCA","Full","Shift","Scramble","Mean","Supervised"],phases=["Separate strips · matching error","Separate strips · pixel error","Interleaved columns · matching error","Interleaved columns · pixel error"]
function mosaic(im,hide){
return '<svg viewBox="0 0 '+im.length+' '+im.length+'" width="175" role="img" aria-label="Pixel intensity map">'+im.flatMap((row,r)=>row.map((v,c)=>'<rect x="'+c+'" y="'+r+'" width="1" height="1" fill="'+(hide&&hide(r,c)?'#f79b64':'rgb('+Array(3).fill(Math.round(255*(1-Math.max(0,Math.min(v,1))))).join(',')+')')+'"/>')).join('')+'</svg>'
}
function viewTile(a,v,k){
let g=Array.from({length:12},()=>Array(12).fill(0)),visible=new Set(a.order[k])
a.order[k].forEach((p,j)=>g[Math.floor(p/12)][p%12]=v[j])
return mosaic(g,(r,c)=>!visible.has(12*r+c))
}
options('scene',phases);options('sample',['First case','Failure with high pixel error']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],mu=a.mean[j],s=a.options.map(o=>o.reduce((r,x,l)=>r+(x-mu[l])*(p[l]-mu[l]),0)),pick=s.indexOf(Math.max(...s))
$('io').innerHTML='<p>Test case '+(1+a.i)+' · '+names[j]+'. Input A, forecast C and actual C. Orange pixels are outside each view. The evaluator restores the locations for display. The learner sees scrambled numbers. The display clips intensities to the visible range.</p>'+viewTile(a,a.x,0)+viewTile(a,p,2)+viewTile(a,a.truth,2)+table(['Candidate','Match score','Choice','Answer'],s.map((q,l)=>[l+1,F(q),l===pick?'Chosen':'',l===a.i%8?'Correct':'']))+'<details><summary>See the eight candidates</summary>'+a.options.map((o,l)=>'<p>Candidate '+(l+1)+'</p>'+viewTile(a,o,2)).join('')+'</details><details><summary>Raw sensor order, rounded</summary>'+table(['Input A','Forecast C','Actual C'],p.map((x,l)=>[F(a.x[l]),F(x),F(a.truth[l])]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
