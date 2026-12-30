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
const names=["Delayed","Random","Fixed","Shift","Immediate","Shadow"],phases=["Ink · all","Ink · first half","Ink · second half","Code · all","Code · first half","Code · second half"]
options('scene',phases);options('sample',['First','Largest error for Delayed']);options('lag',names);options('region',phases)
function grid(x){
return '<svg width="156" viewBox="0 0 120 120" role="img" aria-label="12 by 12 readings with missing values in gold">'+x.map((v,i)=>'<rect width="9.65" height="9.65" x="'+i%12*10+'" y="'+Math.floor(i/12)*10+'" fill="'+(v==null?'#dbb96d':'rgb(15,88,95)')+'" opacity="'+(v==null?1:.04+.96*Math.min(1,Math.max(v,0)))+'"/>').join('')+'</svg>'}
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],s=a.choice[j],u=Array(48).fill(null)
if(j!=5)u.splice(s*12,12,...a.observed[j])
let x=a.x.concat(u)
$('io').innerHTML='<p>Joint test round '+(a.i+1)+' · '+names[j]+(j==5?' skips the inspection and uses the predictor for row ':' chooses row ')+(s+5)+'. Gold cells are hidden. The bottom four rows show the forecast and target. Color is limited to the range from zero to one. Scores use the original numbers.</p>'+table(['Forecast','Actual'],[[grid(x.concat(p)),grid(x.concat(a.truth))]])+signals([['Scores for rows 5 through 8',a.rank[j]]])+'<details><summary>Input and output numbers</summary>'+table(['Row','Visible input'],[0,1,2,3].map(l=>[l+1,V(a.x.slice(l*12,l*12+12))]).concat([[s+5,j==5?'Hidden':V(a.observed[j])]]))+table(['Row','Forecast','Target'],[0,1,2,3].map(l=>[l+9,V(p.slice(l*12,l*12+12)),V(a.truth.slice(l*12,l*12+12))]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Method','Row 5','Row 6','Row 7','Row 8'],names.map((x,h)=>[x,...avg(R.map(r=>r.shares[i][h])).map(F)]))+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
