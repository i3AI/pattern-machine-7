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
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}

const names=['Shared','Independent','Index','Delayed','Lookup','Match','Told'],pic=['Shared','Image only','Pooled','Uniform']
options('scene',['Signal','Pictures']);options('sample',['First','Largest excess vs Match or Image only'])
options('region',['Signal error','First 128','Stable','Switch','Wrong choice','Wrong · first 128','Wrong · stable','Wrong · switch','Initial pictures','Picture return','First 64 back'])
function draw(){
let r=R[n('seed')],a=r.samples[2*n('scene')+n('sample')],i=n('region'),ns=i<8?names:pic
let s='<p>Tick '+a.t+' (zero based).</p>'
if(n('scene'))s+='<p>Command '+a.c+'</p>'+tile(a.x,'Input')+tile(a.y,'Correct output')+a.pred.map((x,k)=>tile(x,pic[k])).join('')
else{
s+='<p>Requested result comes from button '+a.h[a.goal]+'. Signed readings run left to right, five per observation. Plots show the first four rows on individual scales.</p>'+signals([['Input',a.z.flat().slice(0,20)],...a.y.map((y,j)=>['True button '+a.h[j],y.flat().slice(0,20)])])
s+=table(['Model','Chose','Predicted readings for '+a.h[0]+' · first row','Predicted for '+a.h[1]],names.map((v,j)=>[v,a.h[a.choice[j]],...a.pred[j].map(x=>V(x[0]))]))
s+='<details><summary>All 24 rows of input, answers and predictions</summary>'+a.h.map((h,j)=>table(['Input','Truth '+h,...names],a.z.map((z,l)=>[V(z),V(a.y[j][l]),...a.pred.map(v=>V(v[j][l]))]))).join('')+'</details>'+table(['Image slot / signal slot',...r.pairs.map((_,j)=>j)],r.pairs.map((v,j)=>[j,...v]))
}
$('io').innerHTML=s
let values=R.map(x=>x.cost[i].slice(0,ns.length)),m=avg(values)
$('scores').innerHTML=compare(m,DATA.stats[i],ns)+table(['World',...ns],values.map((a,k)=>[k,...a.map(F)]))
}
for(let id of ['scene','seed','sample','region'])$(id).onchange=draw
draw()
