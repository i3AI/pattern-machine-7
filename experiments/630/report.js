const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

function picture(frame,x,y,size,title,marks=[]){
let N=frame.length
return '<div style="display:inline-block;margin:5px"><b>'+title+'</b><br><svg width="160" height="160" viewBox="0 0 '+N+' '+N+'" role="img" aria-label="'+title+'" style="background:#102332">'+frame.map((row,i)=>row.map((v,j)=>v>0?'<rect x="'+j+'" y="'+i+'" width="1" height="1" fill="white" opacity="'+Math.min(1,v)+'"/>':'').join('')).join('')+[[0,0],...marks].map(([i,j],l)=>'<rect x="'+((x+j*size+N)%N)+'" y="'+((y+i*size+N)%N)+'" width="'+size+'" height="'+size+'" fill="none" stroke="'+(l?'#ffb44b':'#15cfbe')+'" stroke-width=".35"/>').join('')+'</svg></div>'
}
const names=['Lower Credit','Lower Shuffle','Lower Fixed','Upper Credit','Upper Shuffle','Upper Fixed','Direct','Change','Align'],dirs=['NW','N','NE','W','E','SW','S','SE']
const binary=x=>x.map(v=>v>0?'1':'0').join('')
const pct=x=>(100*x).toFixed(2)+'%'
options('region',['New pairs','Single digits','Return'])
options('sample',['First','Largest upper Credit disadvantage vs Shuffle'])
options('arm',names)
function draw(){
let i=n('region'),k=n('arm'),h=DATA.rows[n('seed')].samples[2*i+n('sample')],x=h.i%7*4,y=Math.floor(h.i/7)*4
let pick=h.pred.map(a=>a.map((v,j)=>j).sort((p,q)=>a[q]-a[p]).slice(0,h.truth.filter(Boolean).length).map(j=>dirs[j]).join(' '))
$('io').innerHTML='<p>Scene '+(h.visit+1)+', first four of 24 input frames. Teal shows an example region. Correct directions '+dirs.filter((v,j)=>h.truth[j]).join(' ')+'. Scores rank alternatives and are not probabilities.</p>'+h.frames.map((v,l)=>picture(v,x,y,4,'Frame '+(l+1))).join('')+table(['Reader',...dirs,'Top choices'],names.map((v,l)=>[v,...h.pred[l].map(t=>t.toFixed(3)),pick[l]]))+'<p>Measured reader input for '+names[k]+'. '+(k===8?'Shift errors in direction order.':k===7?'Change frequencies, negative to positive.':'Pattern frequencies from 0000 through 1111.')+'</p>'+bars(h.features[k])+'<p>'+h.features[k].map(F).join(' ')+'</p><details><summary>Example messages and brightness predictions</summary><p>Child messages in time then row order. In this table outputs are brightness forecasts rescaled to the original digit range. Four values are ordered north, east, south and west.</p>'+table(['Rule','First child group','Parent bits','First child +1','Parent +2'],['Credit','Shuffle','Fixed','Direct'].map((v,j)=>[v,j===3?'Raw':h.child[j].map(binary).join(' '),binary(h.upper[j]),j===3?'—':V(h.local[0][j].map(x=>(1+x)/2)),V(h.local[1][j===3?4:j].map(x=>(1+x)/2))]))+'</details>'
let b=DATA.rows.map(r=>r.cost[i]),mean=(j,l)=>b.reduce((s,r)=>s+r[j][l],0)/12
$('scores').innerHTML=table(['Method','Ranking','Retrieval'],names.map((v,l)=>[v,pct(mean(0,l)),pct(mean(1,l))]))+table(['World',...names],b.map((r,l)=>[l,...r[0].map(pct)]))+'<details><summary>New-pair differences across 50,000 paired resamples</summary>'+table(['Reference minus comparison','Mean','95% interval','Wins /12'],DATA.stats.flatMap((g,z)=>g.map(([m,l,h,w],j)=>[names[3*z]+' minus '+(names[j]||'Chance'),pct(m),pct(l)+' to '+pct(h),w])))+'</details>'
}
for(let id of ['seed','region','arm','sample'])$(id).onchange=draw
draw()
