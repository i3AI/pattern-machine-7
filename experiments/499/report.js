const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Shared','Adaptive','Recent','Separate','Fresh','Native','Hold'],F=x=>x.toFixed(2),V=x=>x.map(v=>v===null?'?':F(v)).join(' ')
options('domain',['Motors','Registers']);options('seed',R.slice(0,24).map(r=>r.seed));options('place',['First visit, first in order','First visit, second in order','Return, first in order','Return, second in order']);$('place').value='2'
options('step',[1,128,512,3072]);$('step').value='1'
options('period',['Return · first 512','Return · first 128','Return · last 1,024','Return · all','First visit · all','First visit · first 512'])
function draw(){
 const [d,k,j,b,p]=['domain','seed','place','step','period'].map(id=>+$(id).value)
 const block=R[24*d+k].blocks[j],e=block.samples[b],z=S[p]
 $('io').innerHTML='<p>Visible input · '+V(e.x)+'<br>Command · '+V(e.a)+'<br>Next readings · '+V(e.y)+'</p>'+table(['Method','Predicted readings','Error'],K.map((v,i)=>[v,V(e.pred[i]),e.err[i].toFixed(4)]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','Mean error','Shared saving (%)','Native saving (%)'],K.map((v,i)=>[v,z.cost[d][i].toFixed(4),...z.effects[d].map((a,l)=>i===5*l?'—':fmt(a[i]))]))
 $('curve').innerHTML='<div style="display:flex;height:145px;gap:3px;align-items:end">'+block.cost.map((c,i)=>'<div style="flex:1;height:'+Math.max(.1,100*(1-block.trust[i]))+'%;background:#197c78" title="Through move '+128*(i+1)+' · '+F(100*(1-block.trust[i]))+'%"></div>').join('')+'</div><p>Moves 1 to 3,072 · average memory weight '+F(100*(1-block.trust.reduce((a,b)=>a+b)/24))+'%</p>'
}
for(const id of ['domain','seed','place','step','period'])$(id).onchange=draw
draw()
