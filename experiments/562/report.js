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
options('target',['Image','Sound'])
options('sample',['Start','Midpoint','Largest excess error'])
const press=a=>a===16?'Idle':(a<8?'+':'−')+(1+a%8)

const names=['Advice','Fast','Cumulative','Half','Recent','Constant','Exchanged','Zero']
options('model',names);options('phase',['Prediction','Control'])
function draw(){
 let b=n('load'),j=n('target'),r=DATA.rows[12*b+n('seed')],e=r.samples[3*j+n('sample')],t=e.t,l=n('model'),a=r.acts[j][t],id=a[l],i=id%8,sign=id<8?1:-1
 $('signals').innerHTML=table(['Adviser','Constant','Recent','Entry','Fast fraction'],[['Frozen coefficients',...r.beta.map(F),'—'],...r.features[j].map((v,k)=>[k?'Reader':'Translator',...v.map(F),F(r.weights[j][k][0])])])+'<p>Add the weighted feature sum to 0.5 and limit to 0–1. Decision '+t+' · '+names[l]+' · press '+press(id)+'</p>'+gallery([bars('Previous source',e.x[0]),bars('Current source',e.x[1]),...(l<7?[bars('Intermediate',e.msg[l])]:[]),bars('Forecast',e.out[l]),bars('Actual signal',e.target),bars('Request',e.q),bars('Press estimate',e.buttons[i].map(x=>x*sign)),bars('True press effect',e.true[i].map(x=>x*sign))])
 $('choices').innerHTML=table(['Method','Press','Predicted contrast','Actual','Goal'],names.map((v,i)=>[v,press(a[i]),F(e.pred[i]),F(e.hits[i]),'0.04']))
 $('summary').innerHTML=stats(DATA.stats,4*b+2*j+n('phase'),names)
}
for(let id of ['seed','load','sample','target','model','phase'])$(id).onchange=draw
draw()
