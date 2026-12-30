const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','Slice'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'Slice '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['LocalTest','Zero','Fixed1','Fixed2','Fixed3','Averages','ExternalTest'],sources=['Python','Image scans','Noise']
options('scene',sources);options('sample',['First question','Largest far error']);options('lag',['Near','Far']);options('region',sources.flatMap(t=>['Near','Far'].map(v=>t+' · '+v)))
function depth(x){return x.indexOf(0)<0?3:x.indexOf(0)}
function chart(f,k){
let w=512/f.length
return '<svg viewBox="0 0 512 50" role="img" aria-label="Connected levels before each block">'+f.map((g,i)=>'<rect x="'+w*i+'" y="'+(49-depth(g[k])*15)+'" width="'+w+'" height="'+(1+depth(g[k])*15)+'" fill="'+(k?'#b85c33':'#008576')+'"/>').join('')+'<path stroke="#334" d="M256 0V50"/></svg>'}
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],i=n('region'),h=n('lag')*8,f=r.flags[d]
$('io').innerHTML='<p>Active levels from zero to three. The vertical line separates visits, or halves for noise. Intervening visits to the other stream are omitted.</p><b>LocalTest</b>'+chart(f,0)+'<b>ExternalTest</b>'+chart(f,1)+'<p>Second visit, block '+a.t+', record '+a.j+'. LocalTest used '+depth(a.local)+' levels and ExternalTest used '+depth(a.ext)+'.</p>'+signals([['Public reading',a.h]])+table(['Model',0,1,2,3,4,5,6,7],[['Target',...a.y.slice(h,h+8).map(F)],...names.map((v,j)=>[v,...a.p[j].slice(h,h+8).map(F)])])+'<details><summary>Extra inputs alongside the public reading</summary>'+table(['Method','Additional inputs'],names.map((v,j)=>[v,a.inputs[j].length?V(a.inputs[j]):'None']))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Period',...names],[['First',...avg(R.map(x=>x.first[i])).map(F)],['Second',...avg(values).map(F)]])+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
