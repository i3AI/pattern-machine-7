const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Raw','Persist','Sensory','Zero','Separate']
options('item',R.map(r=>r.seed));options('visit',[400,401,800,801,802,820,1000]);options('method',K)
options('window',['Last 100 motion','First 100 sign','Last 100 sign','First 20 back','All returning','First segment back','Next 19 back'])
function draw(){
 const e=R[+$('item').value].examples[+$('visit').value],i=+$('method').value
 $('demo').textContent='Actual change was '+(e.segment>400&&e.segment<=800?['no change','sign reversal']:['right shift','left shift'])[e.choice]+'.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+y.toFixed(2)+'</span>')
 const sites=[1,2,3,4,5,6,7,8]
 $('pairs').innerHTML=table(['Site',...sites],[['Preview',...cells(e.input)],...e.pred.map((x,m)=>[K[m],...cells(x)]),['Actual',...cells(e.target)]])
 $('grid').innerHTML=table(['Input',...sites],e.maps[i].map((x,j)=>[j+1,...cells(x)]))
 const k=Object.keys(R[0].windows)[+$('window').value]
 $('stats').innerHTML=table(['Method','First','Later','Map'],K.map((m,j)=>[m,...[0,1,2].map(b=>(R.reduce((s,r)=>s+r.windows[k][b][j],0)/R.length).toFixed(5))]))
}
for(const id of ['item','visit','method','window'])$(id).onchange=draw
draw()
