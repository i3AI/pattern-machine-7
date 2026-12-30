const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=Object.keys(R[0].motion.models),fmt=a=>a.map(x=>x.toFixed(2)).join(' · ')
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
const w=W[$('world').value],r=R[$('item').value][w],i=$('sample').value
$('demo').innerHTML='<p>Each row is one tick, oldest first. Blue readings are positive and orange readings negative. Darker means farther from zero.</p><svg viewBox="0 0 400 226" width="100%" style="max-width:480px" role="img" aria-label="Eight readings over eight ticks">'+r.views[i].map((v,j)=>v.map((x,k)=>'<rect x="'+50*k+'" y="'+28*j+'" width="48" height="26" fill="'+(x>0?'#206697':'#ae431a')+'" opacity="'+Math.abs(x)+'"><title>'+x.toFixed(4)+'</title></rect>').join('')).join('')+'</svg>'+table(['Network output','Channels 1 to 8'],['message','parallel'].flatMap(k=>[0,1].map(j=>[(k==='message'?'Connected':'Parallel')+(j?' slow':' fast'),fmt(r[k][i].slice(8*j,8*j+8))])))+'<p>Hidden question weights · '+fmt(r.vector)+'</p>'
$('pairs').innerHTML=table(['Reader input','Width','Prediction','Actual answer'],K.map(k=>[k,k==='constant'?0:r.models[k].width,r.models[k].pred[i].toFixed(4),r.target[i].toFixed(4)]))
$('stats').innerHTML=table(['Reader input','Relative error','Standard deviation'],K.map(k=>{let a=R.map(t=>t[w].models[k].relative),u=a.reduce((s,x)=>s+x)/20;return [k,u.toFixed(3),Math.sqrt(a.reduce((s,x)=>s+(x-u)**2,0)/19).toFixed(3)]}))
}
for(const id of ['world','item','sample'])$(id).onchange=draw
draw()
