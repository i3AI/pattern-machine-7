const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Late','Broken','Pair','Fast','Flat','Current'],F=x=>x.toFixed(3)
options('run',R.map(r=>r.seed));options('sample',R[0].examples.map(e=>e.i+' · '+(e.i%4096<2048?'motion':'code')));options('order',['Original','Shuffled']);options('period',['Lifetime','First visits','Returns','First visit tails (1,024)','Return tails (1,024)','First 128 on return'])
function draw(){
 const r=R[$('run').value],e=r.examples[$('sample').value],o=+$('order').value,w=+$('period').value,p=e.pred[o],x=e.current[o],t=e.trace[o]
 $('io').innerHTML='<p>Visible input · '+x.map((v,i)=>e.visible[i]?F(v):'?').join(' / ')+'</p>'+e.visible.map((v,i)=>v?'':'<h4>Channel '+(i+1)+' · target '+F(x[i])+'</h4><p>Live fast '+F(t[0][0][i])+' · slow '+F(t[0][1][i])+'</p>'+table(['Model','Before','After','Retrieved','Memory weight'],K.map((k,j)=>[k,F(p[0][j][i]),F(p[1][j][i]),j<3?F(t[j][4][i]):'—',j<3?F(t[j][5][i]):'—']))).join('')
 const field=['life','visits','visits','tail','tail','start'][w]
 $('graph').innerHTML=table(['Model','Motion before','After','Code before','After'],K.map((k,j)=>[k,...[0,1,2,3].map(i=>{let a=R.map(z=>z[field][o][(i>>1)+([2,4].includes(w)?2:0)][i%2][j]),m=a.reduce((s,v)=>s+v,0)/20,d=Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/20);return F(m)+' ± '+F(d)+'<br><meter min="0" max="1.1" value="'+m+'"></meter>'})]))
 const labels=['motion before','motion after','code before','code after','motion order','code order',...Array(8).fill('visit tail'),...Array(4).fill('early return'),'advantage over Broken and Pair','cost versus Broken and Pair']
 $('fail').innerHTML=table(['Ordered run '+r.seed,'Missed checks'],r.gates.map((g,j)=>[K[j],labels.filter((_,i)=>!g[i]).join(', ')||'None']))
}
for(const id of ['run','sample','order','period'])$(id).onchange=draw
draw()

$('paired').innerHTML=table(['Comparison','Motion gain and 95% interval','Code gain and 95% interval'],[['Pair','1.02% [0.58, 1.45]','4.69% [4.09, 5.34]'],['Broken','2.00% [1.61, 2.39]','4.28% [3.71, 4.90]'],['Late','0.40% [0.18, 0.64]','0.70% [0.45, 0.97]'],['Flat','−27.50% [−29.50, −25.42]','11.45% [10.79, 12.14]']])
