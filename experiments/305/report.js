const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Loop','Neutral','Persist','History','Label'],L=['Late motion','First 100 sign','Last 100 sign','First 20 back','All returning']
options('item',R.map(r=>r.seed));options('visit',[400,401,800,801,820,1000]);options('method',K)
function draw(){
 const e=R[+$('item').value].examples[+$('visit').value],i=+$('method').value
 $('demo').textContent='The actual change was '+(e.segment>400&&e.segment<=800?['no change','sign reversal']:['right shift','left shift'])[e.choice]+'. Green shows positive numbers, orange negative. Stronger color means a larger magnitude.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.abs(y)*.65+')">'+y.toFixed(2)+'</span>')
 $('pairs').innerHTML=table(['Site',1,2,3,4,5,6,7,8],[['Preview',...cells(e.input)],...e.pred.flatMap((a,j)=>a.map((x,m)=>[(j?'Separate ':'Shared ')+K[m],...cells(x)])),['Actual',...cells(e.target)]])
 $('stats').innerHTML=table(['Visit','Shared first','Separate first','Shared later','Separate later'],Object.keys(R[0].windows).map((k,t)=>[L[t],...[0,1,2,3].map(b=>(R.reduce((s,r)=>s+r.windows[k][Math.floor(b/2)][b%2][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','visit','method'])$(id).onchange=draw
draw()
