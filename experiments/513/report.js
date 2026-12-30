const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Repeat','Pair','Forward','Flat','Constant'],N=[256,2048,16384],F=x=>x.toFixed(3),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>'World '+r.seed));options('example',['Step 25000','Step 30000','Largest setback']);options('size',N.map(n=>n+' examples'));options('task',['Common','Pair','Private']);options('base',K.map(k=>'Compare with '+k));$('base').value='2'
function draw(){
const e=R[$('seed').value].examples[$('example').value],i=$('size').value
$('io').innerHTML=table(['Reader at '+e.t,'Input','Output','Target at '+(e.t+8)],K.map((v,j)=>[v,V(e.msg[j]),V(e.out[i][j]),V(e.target)]))+table(['Unit','Input time','Input','Forecast','Target time','Target'],e.pairs.map((v,j)=>[['0 to 1','2 to 3','Upper','0 to 2','0 to 3'][j],v.t,V(v.x),V(v.out),v.target_t,V(v.y)]))
const p=$('task').value,b=$('base').value
$('stats').innerHTML=table(['Examples','Model','Error','Saved %','95% interval','Wins /24','Worst %','World'],N.flatMap((a,l)=>K.map((k,j)=>{let [m,lo,h,n,w,u]=S.effects[l][p][j][b],v=S.cost[l][j][p];return [a,k,'<meter max="3" value="'+v+'"></meter> '+F(v),...(j==b?['base','—','—','—','—']:[F(m),F(lo)+' to '+F(h),n,F(w),u])]})))
}
for(const id of ['seed','example','size','task','base'])$(id).onchange=draw
draw()
