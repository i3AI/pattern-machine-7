const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Long','Recent','Half','Adaptive','Delayed'],F=x=>x.toFixed(2),V=x=>x.map(v=>v===null?'?':F(v)).join(' ')
options('seed',Array.from({length:24},(_,i)=>i));options('diversity',['Two repeated','Eight different']);$('diversity').value='1'
options('phase',['All visits and returns','Sensor change','Motor law change','Return home']);options('period',['Whole visit','First 256','Last 256'])
options('sample',R[0].samples.map(e=>e.t+' · '+['sensors','home','motor law','home'][Math.floor(e.t/1024)%4]))
function draw(){
 const [d,k,j,b,p]=['diversity','seed','sample','phase','period'].map(id=>+$(id).value)
 const e=R[24*d+k].samples[j],z=S[['all','sensors','law','home'][b]][['all','early','late'][p]]
 $('io').innerHTML='<p>Readings · '+V(e.x)+'<br>Motor command · '+V(e.a)+'<br>Next readings · '+V(e.y)+'<br>Recent weight · '+F(100*e.w)+'%</p>'+table(['Method','Forecast','Error'],K.map((v,i)=>[v,V(e.pred[i]),e.err[i].toFixed(4)]))
 $('graph').innerHTML='<p>Mean weight given to Recent · '+F(z.weight[d]*100)+'% <meter min="0" max="1" value="'+z.weight[d]+'"></meter></p>'+table(['Method','Mean error','Adaptive saving vs method','Devices improved'],K.map((v,i)=>{const [a,l,u,n]=z.effects[d][i],x=z.cost[d][i];return [v,x.toFixed(4)+' <meter min="0" max="1" value="'+x+'"></meter>',i===3?'—':F(a)+'% ['+F(l)+', '+F(u)+']',i===3?'—':n+'/24']}))
}
for(const id of ['diversity','seed','sample','phase','period'])$(id).onchange=draw
draw()
