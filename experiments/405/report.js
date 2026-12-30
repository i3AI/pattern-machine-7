const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Third','NoContext','Local','Stale','Product','Sign','Clean'],L=['Third','Product','Blind'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probe','Motion']);options('sample',['First','Last','Worst fast Third in block']);options('block',['1','33','129','255']);options('measure',['Fast device','Probe message','Earlier slow device','Later slow device'])
function draw(){
 const r=R[$('item').value],e=r.examples[3*Number($('block').value)+Number($('sample').value)],b=e.sensors[$('world').value],j=+$('measure').value
 $('info').textContent='Step '+e.t+' · last probe pair '+vec(e.last)+' · slow state '+vec(e.signal)+' · motion '+vec(e.motion)+' · command '+F(e.cmd)
 $('pairs').innerHTML=table(['Fast path','Message used','Device prediction','Target'],K.map((k,i)=>[k,vec(e.codes[i]),F(e.pred[i]),F(e.target)]))
 $('endpoint').textContent='After the block ending at '+e.end+', forecast the device at '+(e.end+32)
 $('far').innerHTML=table(['Long path','Command and scaled products','Prediction','Target'],L.map((k,i)=>[k,vec(e.oldx[i]),F(e.old[i+1]),F(e.old[0])]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('back').innerHTML=table(['Third layer after arrival','Probe forecast','Observed pair'],[[vec(e.motion),vec(e.third),vec(e.actual)]])+table(['Path','Scaled inputs','Predicted pair','Actual pair'],e.features.map((x,i)=>[K[i],vec(x),vec(e.codes[i]),vec(e.actual)]))
 const names=j<2?K:L,key=['device','msg','past','future'][j],a=names.map((k,i)=>R.reduce((s,x)=>s+x[key][i],0)/R.length)
 $('stats').innerHTML=table(['Model','Selected run','Mean','Relative mean'],names.map((k,i)=>[k,F(r[key][i]),F(a[i]),'<div style="height:12px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','world','measure','block'])$(id).onchange=draw
draw()
