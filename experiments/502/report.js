const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Slow','Carry','Uniform','Local','Delay','Flat','Trust'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' '),names=['Ordered','Shuffled','Order returns','Ordered periods pooled']
options('seed',R.map(r=>r.seed));options('phase',names.slice(0,3));options('sample',['First','Last','Largest loss vs Local']);options('period',['Last 32','First eight'])
function draw(){
 const [k,j,b,p]=['seed','phase','sample','period'].map(id=>+$(id).value)
 const a=R[k].probes.filter(x=>x.phase===j),e=[a[0],a[a.length-1],a.reduce((x,y)=>x.cost[0]-x.cost[3]>y.cost[0]-y.cost[3]?x:y)][b],z=S[p]
 $('io').innerHTML='<p>Gap at '+e.t+' · last readings '+V(e.before)+'<br>On return · '+V(e.x)+'<br>Actual next readings · '+V(e.target)+'</p>'+table(['Fast model','Forecast','Before gap','Slow prediction','Measured later'],e.fast.map((v,i)=>[i+1,V(v),F(e.weights[1][i]),F(e.weights[0][i]),F(e.teacher[i])]))+'<p>Weight Trust gave Slow · '+F(100*e.trust)+'%</p>'+table(['Method','Predicted next readings','Error'],K.map((v,i)=>[v,V(e.out[i]),e.cost[i].toFixed(4)]))
 $('mat').innerHTML=table([1,2,3,4,5,6,7,8],e.mat.map(a=>a.map(F)))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Period','Slow saving (%)','Trust saving (%)','Weight on Slow'],names.map((v,i)=>[v,fmt(z.effects[i][3]),fmt(z.trust[i]),'<meter min="0" max="1" value="'+z.cost[i][7]+'"></meter> '+F(100*z.cost[i][7])+'%']))+table(['Mean error',...names],K.map((v,i)=>[v,...z.cost.map(a=>a[i].toFixed(4))]))
}
for(const id of ['seed','phase','sample','period'])$(id).onchange=draw
draw()
