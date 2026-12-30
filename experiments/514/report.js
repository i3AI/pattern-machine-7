const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Group','Mean','Peer','Raw fit','Delayed','Local'],N=['Silent','Fresh'],F=x=>x.toFixed(3),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>'World '+r.seed));options('example',['Fresh','Silent A','Silent B','Largest setback']);options('task',['Common','Pair','Private']);options('base',K.map(k=>'Compare with '+k));$('base').value='5'
function draw(){
const e=R[$('seed').value].examples[$('example').value]
$('io').innerHTML=table(['Reader at '+e.t,'Input','Output','Target at '+(e.t+8)],K.map((v,j)=>[v,V(e.msg[j]),V(e.out[j]),V(e.target)]))+table(['Unit at '+e.clock,'Input','Forecast','Actual '+(e.observed?'':'(hidden)')], [...[0,1,2].map(j=>['Peer '+(j+1)+' at +2',V(e.raw.slice(j*8,j*8+8)),V(e.lower.slice(j*8,j*8+8)),V(e.lowTarget)]),['Group at +8',V(e.lower),V(e.sent[0]),V(e.upperTarget)],['Raw fit at +8',V(e.raw),V(e.sent[3]),V(e.upperTarget)]])
const p=$('task').value,b=$('base').value
$('stats').innerHTML=table(['Sensor','Model','Error','Saved %','95% interval','Wins /24','Worst %','World'],N.flatMap((a,l)=>K.map((k,j)=>{let [m,lo,h,n,w,u]=S.effects[l][p][j][b],v=S.cost[l][j][p];return [a,k,'<meter max="3" value="'+v+'"></meter> '+F(v),...(j==b?['base','—','—','—','—']:[F(m),F(lo)+' to '+F(h),n,F(w),u])]})))
}
for(const id of ['seed','example','task','base'])$(id).onchange=draw
draw()

