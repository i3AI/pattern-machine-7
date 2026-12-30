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
const R=DATA.rows,avg=a=>a[0].map((_,l)=>a.reduce((s,x)=>s+x[l],0)/a.length)
const bit=x=>x.map(v=>v>0?'1':'0').join('')
const regions=['Digits · 1','Digits · 4','Digits · 12','Waves · 1','Waves · 4','Waves · 12','Digits · returns','Waves · returns']
options('region',regions)
$('region').value='6'
options('sample',[...Array.from({length:6},(_,i)=>'Visit '+(i+1)),'Largest disadvantage'])
function frames(a){let x=a.j%7*4,y=Math.floor(a.j/7)*4;return '<p>Frame '+a.t+' · '+regions[Math.floor(a.t/384)+(Math.floor(a.t/192)+n('seed'))%2*3]+'. The teal square supplies the inputs. Orange marks diagonal answers five frames later.</p>'+a.frames.map((v,i)=>picture(v,x,y,4,'Input '+(i+1))).join('')+picture(a.future,x,y,4,'Five frames later',[[-1,-1],[-1,1],[1,1],[1,-1]])}
const names=['Loop','Reader','Private','Moved','Previous','Wide','Shift once']
function draw(){
let a=R[n('seed')].samples[n('sample')],i=n('region'),b=R.map(x=>x.cost[i]),m=avg(b),l=a.l,h=l<4?0:2,x=a.j%7*4+l%2*2,y=Math.floor(a.j/7)*4+Math.floor(l%4/2)*2
$('io').innerHTML='<p>Block ending at '+a.t+'. Teal marks the child with the largest disadvantage against Reader. Orange marks the answers. Only its two input frames are shown before the outcome.</p>'+a.frames.slice(h,h+2).map((v,k)=>picture(v,x,y,2,'Input '+(k+1))).join('')+picture(a.future,x,y,2,'Answer',[[-1,0],[0,1],[1,0],[0,-1]])+table(['Method','Expectation','Bits','North','East','South','West'],[['Answer','—','—',...a.target.map(F)],...names.map((v,k)=>[v,k==6?'Shifted':k==2?'—':V(a.c[k]),bit(k==6?a.alt:a.allbits[k][l]),...a.pred[k].map(F)])])+'<details><summary>Upper inputs and next expectations</summary><p>Four groups of bits from each half-block form the input. The next expectation is shown for the same child position.</p>'+table(['Method','Inputs','Parent bits','Next'],[0,1,3,5].map((k,r)=>[names[k],a.allbits[k].map(bit).join(' '),k==5?'Direct':bit(a.code[r]),V(a.next[k].slice(4*l,4*l+4))]))+'</details>'
$('scores').innerHTML=table(['Method','Error','Difference','95% interval','Loop wins /12'],names.map((v,k)=>[v,F(m[k]),F(m[k]-m[0]),i<6?'—':DATA.stats[i-6][k].slice(1,3).map(F).join(' to '),k?b.filter(z=>z[0]<z[k]).length:'—']))+'<p>Shifting feedback changed '+(100*m[13]).toFixed(2)+'% of Loop bits.</p>'
}
for(let id of ['region','seed','sample'])$(id).onchange=draw
draw()
