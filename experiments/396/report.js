const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Residual','Local','Upper','Joint','Wrong','NoContext','Observed'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('world',['Probes','Motion'])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
options('receiver',[1,2,3,4])
function draw(){
 const h=+$('world').value,r=R[+$('item').value].rows[h],j=+$('receiver').value,u=+$('unit').value
 if($('sample').which!==h){options('sample',r.examples.map((e,i)=>e.b+' · '+['first','worst readings','worst movement'][i%3]));$('sample').which=h}
 const e=r.examples[+$('sample').value],truth=e.outputs[4+j].flat(),v=[truth,e.pred[1][j].flat(),e.pred[0][j].flat()],m=Math.max(...v.flat().map(Math.abs),.001)
 $('demo').textContent='Batch '+e.b+' · Step '+e.k+' · Movement command '+F(e.cmd)+' · Actual movement '+F(e.target)
 $('chart').innerHTML='<svg viewBox="0 0 500 '+(30*truth.length)+'" width="100%" role="img" aria-label="Forecast comparison"><path d="M250 0V260" stroke="#aaa"/>'+v.map((a,i)=>a.map((x,k)=>'<circle cx="'+(250+235*x/m)+'" cy="'+(8+30*k+i*7)+'" r="3.6" fill="'+['#172730','#cc6611','#13775b'][i]+'"/>').join('')).join('')+'</svg>'
 $('inputs').innerHTML=table(['Input','Local prediction','Actual'],e.inputs[u].map((x,i)=>[vec(x),vec(e.local[u][i]),vec(e.outputs[u][i])]))+table(['Sources','Upper forecast','Measured messages'],[[vec(e.z.slice(0,4)),vec(e.upper),vec(e.z.slice(4))]])+table(['Inputs','Values'],[['History',vec(e.history)],['Context',vec(e.h)],['Old context',vec(e.old)]])
 $('pairs').innerHTML=table(['Method','Message','Forecast','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.messages[i][j]),vec(e.pred[i][j].flat()),vec(truth),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Method','Readings','Movement'],K.map((x,i)=>[x,...[0,1].map(j=>F(R.reduce((s,a)=>s+a.rows[h].score[j][i],0)/R.length))]))
}
for(const id of ['item','world','sample','receiver','unit'])$(id).onchange=draw
draw()
