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
const names=['Repeat','Direct','Variance','Pool','Flat','Constant']
options('sample',['First new pair','First solo','First return','Worst Repeat loss vs Flat'])
options('period',['New pairs','Solo','Return','All'])
$('period').value='3'
function draw(){
let a=DATA.rows[n('seed')].samples[n('sample')],x=a.i%7*4,y=Math.floor(a.i/7)*4,k=n('period')
$('io').innerHTML='<p>Ending at frame '+a.t+'. Teal outlines the input square. Orange marks the four answers. We show the square with the largest disadvantage for Repeat against Flat in this frame.</p>'+a.frames.map((v,i)=>picture(v,x,y,4,'Input '+(i+1))).join('')+picture(a.future,x,y,4,'Five frames later',[[-1,-1],[-1,1],[1,1],[1,-1]])+table(['Output','Upper left','Upper right','Lower right','Lower left'],[['Answer',...a.target.map(F)],...names.map((v,i)=>[v,...a.pred[i].map(F)])])+'<details><summary>Measured inputs and messages</summary><p>64 input values in child order '+V(a.x)+'</p>'+table(['Child','Repeat','Variance'],a.child.map((v,i)=>[i,V(v),V(a.varChild[i])]))+table(['Message','Reader input'],names.map((v,i)=>[v,V(a.code[i])||'Intercept only']))+'</details>'
$('scores').innerHTML=table(['Model','Error','Difference','95% interval','Repeat wins /12'],DATA.stats[k].map(([m,l,h,w],i)=>[names[i],F(DATA.rows.reduce((s,r)=>s+r.cost[k][i],0)/12),F(m),F(l)+' to '+F(h),i?w:'—']))
}
for(let id of ['seed','sample','period'])$(id).onchange=draw
draw()
