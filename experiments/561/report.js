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

const n=id=>+$(id).value
const names=['Advice','Fast','Cumulative','Half','Recent','Previous','Wrong port','Zero']
const role=['Always fixed','Always changing','Fixed then changing','Changing then fixed']
options('delay',['One tick','Three ticks'])
options('port',role)
options('sample',['Visit 8','Visit 24','Visit 40','Largest excess over Previous'])
options('phase',['All scored','Before switch','First eight after switch','Last 16','Return all','Return before','Return first eight','Return last 16',...role.map(v=>'Last 16 · '+v)])
function draw(){
 const b=n('load'),i=n('delay'),r=DATA.rows[b*12+n('seed')],j=r.roles.indexOf(n('port')),e=r.samples[16*i+4*j+n('sample')],t=e.t,w=r.weights[t][i][j]
 $('signals').innerHTML='<p>Visit '+t+' · missing tick '+(1+e.n+(i?3:1))+'. All measured channels have green positive and orange negative bars. Each caption gives its scale.</p>'+gallery([bars('Previous source',e.x[0]),bars('Current source',e.x[1]),...e.out.map((v,l)=>bars(names[l],v)),bars('Hidden target',e.target)])+table(['Upper input','Constant','Recent error contrast','Previous return contrast'],[['Features',...r.features[t][i][j].map(F)],['Learned coefficients',...r.coeff[t].map(F)]])+'<p>Advice adds the weighted feature sum to 0.5 and limits the result to 0–1. Fast weights appear below.</p>'+table(['Method',...names.slice(0,7)],[['Fast fraction',...w.map(F)]])+'<h3>First observed return used for teaching</h3>'+gallery([bars('Previous source',e.rx[0]),bars('Current source',e.rx[1]),bars('Fast',e.ret[1]),bars('Cumulative',e.ret[2]),bars('Advice',e.ret[0]),bars('Actual return',e.teach)])
 $('trace').innerHTML='<svg viewBox="0 0 480 110" role="img" aria-label="Fraction assigned to Fast over 48 visits"><path d="M0 5H480 M0 105H480 M240 5V105" stroke="#aaa"/><polyline fill="none" stroke="#14685a" stroke-width="2" points="'+r.weights.map((a,l)=>[l*10+5,105-100*a[i][j][0]].join(',')).join(' ')+'"/></svg><p>Measured Fast fraction by visit, from 0 at bottom to 1 at top. Vertical line marks visit 24.</p>'
 $('summary').innerHTML=stats(DATA.stats,b*24+2*n('phase')+i,names)
}
for(let id of ['seed','load','sample','delay','port','phase'])$(id).onchange=draw
draw()
