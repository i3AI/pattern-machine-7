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
const base=['Blend','Fast','Cumulative','Equal'],names=[...base,'Zero',...base.map(v=>'Swapped '+v),...base.map(v=>'Direct '+v)]

const stableLabels=['Image +1','Image +3','Sound +1','Sound +3'].map(a=>'Stable · '+a)
const phases=['Return early','Return late','New early','New late','Visible','All gaps'].flatMap(a=>['Image','Sound'].map(v=>a+' · '+v))
options('target',[...stableLabels,...phases.slice(0,8)])
options('sample',['First','Largest excess vs Fast'])
options('phase',[...stableLabels,...phases])
function draw(){
 let b=n('load'),r=DATA.rows[12*b+n('seed')],j=n('target'),p=n('phase'),fixed=j<4,e=fixed?r.samples[j][n('sample')]:r.ex[j-4]
 $('signals').innerHTML='<p>Tick '+e.t+' · Fast weight '+(fixed?'on translator, reader and direct link '+V(r.wt[j]):F(e.w))+'</p>'+gallery([bars('Previous',e.x[0]),bars('Current',e.x[1]),...(fixed?[...e.msg.map((a,i)=>bars(base[i]+' bridge',a)),bars('Actual bridge',e.actual)]:[]),...e.out.map((a,i)=>bars(names[i],a)),bars('Target',e.target)])
 $('summary').innerHTML=stats(DATA.stats,16*b+p,p<4?names:names.slice(0,5))
}
for(let id of ['seed','load','sample','target','phase'])$(id).onchange=draw
draw()
