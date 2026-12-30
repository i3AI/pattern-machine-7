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
options('sample',['Original','Changed','Return','Largest excess over Raw'])
options('phase',['All blackouts','Original','Changed','Return','First on return','Later on return','Fully visible'])
const n=id=>+$(id).value
function draw(){
 const j=n('target'),h=j%2?3:1,b=n('load'),r=DATA.rows[b*12+n('seed')],e=r.samples[4*j+n('sample')],u=1-Math.floor(j/2),p=n('phase')
 $('summary').innerHTML=stats(DATA.stats,28*b+(p===6?24+j:6*j+p),p===6?['Local','Copy']:names)
 render(e,u,h)
}
for(let id of ['seed','load','target','sample','phase'])$(id).onchange=draw

const names=['Trajectory','Single','History','Two times','Raw','State','Delayed','Local','Zero','Known']
function render(e,u,h){
 $('signals').innerHTML='<h3>Tick '+e.t+' · available '+(u?'sound':'image')+'</h3>'+gallery([bars('Previous',e.x[0]),bars('Current',e.x[1]),...e.f.flatMap((a,i)=>[bars('Local forecast +'+(2*i+1),a),...(e.other[i]?[bars('Actual +'+(2*i+1),e.other[i])]:[])])])+'<h3>Messages and privileged input</h3>'+gallery([bars('True physical state',e.state),...e.z.map((a,i)=>bars(names[i],a))])+'<h3>Missing sensor at tick '+(e.t+h)+'</h3>'+gallery([bars('Local previous',e.held[0]),bars('Local held',e.held[1]),...e.out.map((a,i)=>bars(names[i],a)),bars('Target',e.target)])
}
draw()
