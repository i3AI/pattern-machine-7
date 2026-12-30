const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Aligned','Ordered','Frozen','Persistent','Raw','Mean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),pct=x=>(100*x).toFixed(1)+'%'
options('item',R.map((r,i)=>i?'Probe '+r.seed:'Text'));options('task',['A','B','C']);options('sample',['First','Second','Third','Fourth'])
function draw(){
 const i=+$('item').value,r=R[i],j=+$('task').value,e=r.examples[$('sample').value],b=e.local,h=j===2?(i?['First','Second','First squared','Second squared']:['Upper','Lower','Newline','Other']):i?['Now','+1','+4','+8']:['Letters','Digits','Whitespace','Other'],part=a=>a.slice(j*4,j*4+4).map(F)
 $('info').textContent='Origin '+e.t+' · last map refresh at '+e.state.stop+' observations · question '+['A','B','C'][j]
 $('pairs').innerHTML=table(['Method',...h],[['Target',...part(e.target)],...K.map((k,v)=>[k,...part(e.pred[v])])])
 $('ins').innerHTML=table(['Stage','Input','Prediction','Actual'],[['Tested unit',vec(b.x),vec(b.p),vec(b.y)],...e.sent.map((x,k)=>[K[k],vec(k===2?e.state.fixedinput:e.state.input),vec(x),vec(e.state.targets[k])])])
 $('sub').innerHTML=table(['Projection','Prediction','Observed'],e.sent.map((v,k)=>[K[k],vec(v),vec(e.state.targets[k])]))
 $('extra').innerHTML=i?table(['First probe per sensor','Input','Forecast','Reading'],e.lower.before.map((x,k)=>[k+1,vec(x),vec(e.lower.forecast[k]),vec(e.lower.truth[k])])):''
 $('raw').innerHTML=table(['Reader','Standardized inputs including constant'],K.map((k,v)=>[k,vec(e.inputs[v])]))
 const group=i?R.slice(1):R.slice(0,1)
 const a=K.map((k,v)=>group.reduce((s,x)=>s+x.score[v][j],0)/group.length)
 $('stats').innerHTML=table(['Method','Selected error','Mean error','Gain retained','Relative error'],K.map((k,v)=>[k,F(r.score[v][j]),F(a[v]),a[4]<=.95*a[5]?pct((a[5]-a[v])/(a[5]-a[4])):'Inconclusive','<div style="height:10px;background:teal;width:'+100*a[v]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
