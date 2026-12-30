const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Frozen','Specialist','Equal','Replace'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' '),names=['Original','New','Original returns']
options('seed',R.map(r=>r.seed));options('phase',names);$('phase').value='1';options('sample',['First','Last','Largest fast loss to Replace']);options('period',['Last 32','First eight']);options('method',K);$('method').value='1'
function draw(){
 const [k,j,b,p,h]=['seed','phase','sample','period','method'].map(id=>+$(id).value)
 const a=R[k].probes.filter(x=>x.phase===j),e=[a[0],a[a.length-1],a.reduce((x,y)=>x.fast[1]-x.fast[3]>y.fast[1]-y.fast[3]?x:y)][b],z=S[p]
 $('io').innerHTML='<p>Gap at step '+e.t+' · returning readings '+V(e.x)+'<br>Actual next readings · '+V(e.y)+'</p>'+table(['Fast model','Prediction','Before gap','Slow forecast','Measured later'],e.raw[h].map((v,i)=>[i+1,V(v),F(e.input[h][i]),F(e.weights[h][0][i]),F(e.target[h][i])]))+table(['After gap','Predicted readings','Error'],['Slow','Local','Trust'].map((v,i)=>[v,V(e.out[h][i]),e.cost[h][i].toFixed(4)]))
 $('graph').innerHTML=table(['How models learn','Fast error','Slow error','Local error','Trust error','Slow saving vs Local (%)'],K.map((v,i)=>{const [a,l,u]=z.slow[j][i];return [v,...z.mean[j][i].slice(0,4).map(x=>x.toFixed(4)),F(a)+' ['+F(l)+', '+F(u)+']']}))
 $('compare').innerHTML=table(['Period','Specialist fast error','Replace fast error'],names.map((v,i)=>[v,...[1,3].map(m=>{const x=z.mean[i][m][0];return '<meter min="0" max="1.3" value="'+x+'"></meter> '+x.toFixed(4)})]))
}
for(const id of ['seed','phase','sample','period','method'])$(id).onchange=draw
draw()
