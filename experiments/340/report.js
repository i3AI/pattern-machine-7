const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Raw','Align','Replay','Freeze'],W=['stable','moving'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',W);options('period',['Early','Middle','Late']);options('sample',['First','Highest Align loss','Biggest Align gain over Freeze']);options('model',K)
$('world').value='1';$('period').value='2';$('model').value='1'
function draw(){
 const w=W[+$('world').value],v=+$('period').value,r=R[+$('item').value][w],e=r.examples[v*3+(+$('sample').value)],m=+$('model').value
 $('demo').textContent='Tick '+(e.t+1)+'. Sensor input ['+vec(e.x)+']. Actual future point ['+vec(e.truth)+']. Privileged reference predicts ['+vec(e.reference)+'] from ['+vec(e.current)+']. Orange is the forecast and teal is the actual outcome.'
 $('plot').innerHTML='<svg viewBox="0 0 460 200" role="img" aria-label="Fixed and freshly calibrated angle forecasts" style="width:100%;max-width:560px">'+e.forecast[m].map((p,i)=>{
 const r=67/Math.max(1,Math.hypot(...p))
 return '<g transform="translate('+(115+i*230)+' 90)"><circle r="'+r+'" stroke="#98aeb3" fill="none"/>'+[e.truth,p].map(([x,y],j)=>'<path d="M0 0L'+r*x+' '+(-r*y)+'" stroke="'+(j?'#ce641f':'#08776b')+'" stroke-linecap="round" stroke-width="'+(j?3:6)+'"/>').join('')+'<text y="96" text-anchor="middle" fill="#254960">'+K[m]+' · '+(i?'fresh':'fixed')+' '+F(e.loss[m][i])+'</text></g>'}).join('')+'</svg>'
 $('pairs').innerHTML=table(['Model','Upper state','Fixed output','Fresh output'],K.map((k,i)=>[k,vec(e.state[i]),...e.forecast[i].map(vec)]))
 const mean=(i,j,k)=>R.reduce((s,a)=>s+a[w].windows[j][i][k],0)/R.length
 $('stats').innerHTML=table(['Method','Early','Middle','Late','Both streams passed'],K.map((k,i)=>[k,...[0,1,2].map(j=>[0,1].map(h=>F(mean(i,j,h))).join(' / ')),R.filter(a=>a.passes[i]).length+'/20']))
}
for(const id of ['item','sample','model','period','world'])$(id).onchange=draw
draw()
