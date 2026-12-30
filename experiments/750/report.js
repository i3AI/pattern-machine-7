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
const names=["Group","Pool","Shuffle","Recent","Similar","Named","Given","Fixed"]
options('scene',['Hidden pixels','Choice positions']);options('sample',['First','Largest Group error']);options('lag',names);options('menu',Array.from({length:22},(_,i)=>i+1));options('region',['Squared error','Missed ink'])
function raster(a,mask,spots,pick){
return '<svg viewBox="0 0 140 140" style="min-width:140px;max-width:240px;width:100%" role="img" aria-label="Digit on a 14 by 14 grid">'+a.map((x,j)=>{let v=Math.min(255,Math.max(0,Math.round((1-x)*255))),hide=mask&&!mask.includes(j),s=pick===j?'#da4a05':spots.includes(j)?'#028b88':'none';return '<rect x="'+10*(j%14)+'" y="'+10*Math.floor(j/14)+'" width="10" height="10" fill="'+(hide?'#a2b0bf':'rgb('+[v,v,v].join(',')+')')+'" stroke="'+s+'" stroke-width="1.7"><title>Pixel '+j+' · '+(hide?'unseen':F(x))+'</title></rect>'}).join('')+'</svg>'
}
function draw(){
let r=R[n('seed')],a=r.data[n('sample')],i=n('region'),j=n('lag'),m=n('menu'),pos=a.q.slice(16+8*m,24+8*m),visible=a.q.slice(0,16)
let best=x=>pos.reduce((k,l)=>x[k]>=x[l]?k:l),p=a.p[j],spots=n('scene')?pos:[]
$('io').innerHTML='<p>Test image '+(a.j+1)+'. Gray-blue squares were hidden. Select Choice positions to outline eight alternatives in green and the selected or best square in orange. Each prediction panel shows estimates at all positions. Only unseen pixels are scored. Display shades are clipped to the ink range.</p>'+table(['16 inputs',names[j]+' predictions','True digit '+a.label],[[raster(a.x,visible,spots,-1),raster(p,null,spots,n('scene')?best(p):-1),raster(a.x,null,spots,n('scene')?best(a.x):-1)]])+'<p>Pixel indices run from 0 to 195 by row. For this menu the learner missed '+F(a.x[best(a.x)]-a.x[best(p)])+' ink.</p>'+table(['Pixel','Forecast','Truth','Decision'],pos.map(l=>[l,F(p[l]),F(a.x[l]),(best(p)==l?'Chosen ':'')+(best(a.x)==l?'Best':'')]))+'<details><summary>Observed pixel values</summary>'+table(['Pixel','Ink'],visible.map(l=>[l,F(a.x[l])]))+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region','menu'])$(id).onchange=draw
draw()
