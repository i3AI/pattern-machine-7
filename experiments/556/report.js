const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}


function bars(name,x){
 let n=Math.max(1,...x.map(Math.abs))
 return '<figure style="width:224px;margin:5px"><svg viewBox="0 0 224 96" role="img" aria-label="'+name+'" style="background:#f3f6f6"><path d="M0 48H224" stroke="#777"/>'+x.map((v,i)=>'<rect x="'+(i*224/x.length+1)+'" y="'+(48-44*Math.max(0,v)/n)+'" width="'+(224/x.length-2)+'" height="'+44*Math.abs(v)/n+'" fill="'+(v>0?'#18695f':'#bc5639')+'"><title>'+F(v)+'</title></rect>').join('')+'</svg><figcaption>'+name+' · ±'+n.toFixed(2)+'</figcaption></figure>'
}
const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
options('seed',DATA.rows.slice(0,12).map(r=>'World '+r.seed))
options('load',['Three','Nine'])
options('target',['Image +1','Image +3','Sound +1','Sound +3'])

options('sample',['First test','Midpoint','Largest excess over Zero'])
const n=id=>+$(id).value

const names=['Forecast','Raw','Swapped forecast','Swapped raw','Actual forecast','Actual raw','Direct','Zero']
function draw(){
 const j=n('target'),b=n('load'),e=DATA.rows[b*12+n('seed')].samples[3*j+n('sample')]
 $('signals').innerHTML='<h3>Tick '+e.t+' · available source</h3>'+gallery([bars('Previous',e.src[0]),bars('Current',e.src[1]),bars('Translated forecast',e.a[0]),bars('Translated raw',e.a[1])])+'<h3>Bridge diagnostics only</h3>'+gallery([bars('Previous',e.x[0]),bars('Current',e.x[1]),bars('Local +1',e.local[0]),bars('Actual +1',e.actual[0]),bars('Local +3',e.local[1]),bars('Actual +3',e.actual[1]),bars('Forecast message',e.z[0]),bars('Raw message',e.z[1])])+'<h3>Destination</h3>'+gallery([...e.out.map((v,i)=>bars(names[i],v)),bars('Actual',e.target)])
 $('summary').innerHTML=stats(DATA.stats,4*b+j,names)
}
for(let id of ['seed','load','target','sample'])$(id).onchange=draw
draw()
