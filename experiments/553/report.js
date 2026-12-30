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

options('target',['Missing image','Missing sound'])
const n=id=>+$(id).value
function weights(e){
 return table(['Model age in ticks','Same mapping at save','Weight'],e.w.map((x,i)=>[i?e.age[i-1]:'Live',i?(e.same[i-1]?'Yes':'No'):'—','<meter max="1" value="'+x+'"></meter> '+F(x)]))
}

const names=['Selected','Live','Equal','Reversed','Labeled','Zero']
options('sample',['First return · early','First return · late','New · early','New · late','Last return · early','Last return · late','Largest eight-step excess over Live'])
options('phase',['Return early','Return late','New early','New late'])
function draw(){
 const b=n('load'),j=n('target'),e=DATA.rows[b*12+n('seed')].samples[n('sample')*2+j]
 $('signals').innerHTML='<p>Tick '+e.t+' · '+(e.b?'late':'early')+'</p>'+gallery([bars('Previous',e.x[0]),bars('Current',e.x[1]),bars('Compressed input',e.message),...e.out.map((v,i)=>bars(names[i],v)),bars('Actual',e.target)])
 $('bank').innerHTML=weights(e)
 $('summary').innerHTML=stats(DATA.stats,b*8+2*n('phase')+j,names)
}
for(let id of ['seed','load','target','sample','phase'])$(id).onchange=draw
draw()
