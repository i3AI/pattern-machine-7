const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}
function dots(group,marked,h){
return '<svg role="img" aria-label="Measured groups and selected sites" viewBox="0 0 640 '+(20*Math.ceil(group.length/32))+'" width="100%" style="max-width:640px">'+group.map((v,j)=>'<circle cx="'+(10+20*(j%32))+'" cy="'+(10+20*Math.floor(j/32))+'" r="7" fill="'+['#269275','#e67722','#8261be','#13b6de','#c24b60','#938264','#3452ae','#969e1a'][v]+'" stroke="'+(j==h?'yellow':marked[j]?'#132442':'none')+'" stroke-width="3"><title>Site '+j+' · group '+v+'</title></circle>').join('')+'</svg>'
}


const names=['Upper','Local','Delayed','Random','Pooled','Told'],hs=['+1','+8']
options('scene',['Visit 1','Visit 2','Visit 3','Visit 4','First source alone · return']);options('sample',['First scored','Largest +8 loss vs Local']);options('lag',hs)
options('region',['Text','Handwriting','Text return','Handwriting return','First source back','Isolated return','First text','First handwriting'].flatMap(v=>hs.map(h=>v+' '+h)))
function draw(){
let k=n('seed'),r=R[k],s=n('scene'),h=n('lag'),idx=2*s+n('sample'),a=r.samples[idx],i=n('region'),u=a.upper[h],ans=DATA.truth[k][idx][h],src=(k+s)%2?'Handwriting':'Text'
$('io').innerHTML='<p>'+src+' · tick '+a.t+' · measured inputs, predictions and outcomes, rounded. The first input is a constant. Green is positive and orange negative. Each chart scales to its largest value.</p>'+signals([['History with constant',a.x],['Correct reading at '+hs[h],a.target[h]]])+table(['Model','Prior weights','Predicted values','Squared error per coordinate'],names.map((name,j)=>[name,V(a.weights[h][j]),V(a.pred[h][j]),F(a.pred[h][j].reduce((sum,x,l)=>sum+(x-a.target[h][l])**2,0)/4)]))+'<h3>What did the slow copies predict?</h3><p>Each predicts four relative scores for the following block. Delayed holds the result for four more blocks. Use First scored for a complete block.</p>'+table(['Copy','Last four blocks with constant','Forecast','Actual mean scores'],['Upper','Delayed'].map((v,j)=>[v,V(u.x[j]),V(u.forecast[j]),ans?V(ans[j]):'Beyond stream']))+'<details><summary>Individual predictors before mixing</summary>'+table(['Model','1','2','3','4'],names.map((v,j)=>[v,...a.parts[h][j].map(V)]).concat(['Upper slow','Delayed slow'].map((v,j)=>[v,...u.parts[j].map(V)])))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
