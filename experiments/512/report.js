const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Repeat','Direct','Frozen','FixedDirect','Forward','Constant'],A=['End','Start','None','All'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>'World '+r.seed));options('layout',A);options('sample',['Before','Early','Late','Restored','Largest setback']);options('period',['Before','First 512','Last 1024 changed','First 512 back','Last 1024 back']);$('period').value='2';options('mode',['End Repeat vs each row','Each row vs its Constant'])
function draw(){
const e=R[$('seed').value].conditions[$('layout').value].samples[$('sample').value]
$('io').innerHTML=table(['Reader at '+e.t,'Input','Output','Target at '+(e.t+8)],K.map((v,i)=>[v,V(e.msg[i]),V(e.out[i]),V(e.target)]))+table(['Unit','Input time','Input','Forecast','Target time','Target'],e.examples.map((v,i)=>[(i>3?'Fixed ':'Live ')+['0 to 1','2 to 3','Upper','0 to 3'][i%4],v.t,V(v.x),V(v.out),v.target_t,V(v.y)]))
const p=$('period').value,Z=+$('mode').value?S.skill:S.effects
$('stats').innerHTML=table(['Layout','Model','Error','Saved %','95% interval','Wins /24','Worst %','World'],A.flatMap((a,i)=>K.map((k,j)=>{let [m,l,h,n,w,b]=Z[i][p][j],v=S.cost[i][p][j];return [a,k,'<meter max="5" value="'+v+'"></meter> '+F(v),F(m),F(l)+' to '+F(h),n,F(w),b]})))
}
for(const id of ['seed','layout','sample','period','mode'])$(id).onchange=draw
draw()
