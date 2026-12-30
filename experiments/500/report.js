const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Learned','Direct','Equal','Reverse','Trust'],F=x=>x.toFixed(2),V=x=>x.map(v=>v===null?'?':F(v)).join(' '),names=['Stable motors','Stable registers','Changed motors','Changed registers']
options('cell',names);options('seed',R.slice(0,24).map(r=>r.seed));options('place',['First in order','Second in order'])
options('step',[1,128,512,3072]);$('step').value='1'
options('period',['First 512','First 128','Last 1,024','Whole return'])
function draw(){
 const [d,k,j,b,p]=['cell','seed','place','step','period'].map(id=>+$(id).value)
 const block=R[24*d+k].blocks[j+2],e=block.samples[b],z=S[p]
 $('io').innerHTML='<p>Readings · '+V(e.x)+'<br>Command · '+V(e.a)+'<br>Next readings · '+V(e.y)+'<br>Trust given to Learned · '+F(100*e.w)+'%</p>'+table(['Method','Forecast','Error'],K.map((v,i)=>[v,V(e.pred[i]),e.err[i].toFixed(4)]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Condition','Learned','Direct','Trust','Learned saving vs Direct (%)','Weight on Learned'],names.map((v,i)=>[v,...[0,1,4].map(h=>z.cost[i][h].toFixed(4)),fmt(z.advantage[i]),'<meter min="0" max="1" value="'+z.weight[i]+'"></meter> '+F(100*z.weight[i])+'%']))
 $('comp').innerHTML=table(['Method','First in order','Second in order','Trust saving here (%)','Trust saving across conditions (%)'],K.map((v,i)=>[v,...z.orders[d].map(a=>a[i].toFixed(4)),...([d,4].map(h=>i===4?'—':fmt(z.effects[h][i])))]))
}
for(const id of ['cell','seed','place','step','period'])$(id).onchange=draw
draw()
