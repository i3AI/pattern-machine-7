const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=v=>v.reduce((s,x)=>s+x,0)/v.length;
const names={recursive:'Two forecasts',single:'One forecast',ideal:'Perfect positions',direct:'Two frames',full:'Three frames',wide:'Three frames, wider'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),j=+get('step').value,i=get('clip').value-1,c=r.clips[i];
 const pos=v=>v.slice(0,12).indexOf(Math.max(...v.slice(0,12)))+1;
 get('movie').innerHTML='<div style="display:flex;flex-wrap:wrap">'+c.map((f,t)=>'<div style="text-align:center">Tick '+t+'<svg style="width:95px;display:block" viewBox="0 0 100 100" role="img" aria-label="Position '+pos(f)+'">'+f.slice(0,12).map((x,k)=>'<circle cx="50" cy="12" r="'+(x?6:3)+'" fill="'+(x?(t<3?'#006e6a':'#b84425'):'#acbaba')+'" transform="rotate('+30*k+' 50 50)"/>').join('')+'<text x="50" y="55" text-anchor="middle">'+pos(f)+'</text></svg>'+f.slice(12).map(x=>x?'●':'○').join(' ')+'</div>').join('')+'</div><p>Green marks the observed frames. Orange shows what happened later. Four lights below each ring show the background.</p>';
 let s='<table><tr><th>Input</th><th>Correct</th><th>Spread</th><th>Error</th></tr>',p='<p>Positions run clockwise from 1 at the top. Expand to see inputs in groups of 16 and output probabilities. The final four values are background.</p>';
 function sample(label,input,out,truth,target){
 return '<details><summary>'+label+' · predicted '+pos(out)+' · actual '+pos(truth)+'</summary><p>Input '+input.join('').match(/.{16}/g).join(' / ')+'</p><p>Output '+out.map(x=>x.toFixed(3)).join(' ')+'</p><p>Target '+target.join('')+' · observed '+truth.join('')+'</p></details>';
 }
 p+=sample('First network',c[0].concat(c[1]),r.lower.output[i],c[2],c[2]);
 for(const [k,label] of Object.entries(names)){
 const a=rows.map(x=>x.history[k][j]),m=mean(a.map(x=>x.acc)),sd=Math.sqrt(a.reduce((s,x)=>s+(x.acc-m)**2,0)/(a.length-1));
 s+='<tr><td>'+label+'</td><td>'+pc(m)+'<div style="background:#006e6a;height:6px;width:'+pc(m)+'"></div></td><td>'+(100*sd).toFixed(2)+'</td><td>'+pc(mean(a.map(x=>x.error)))+'</td></tr>';
 p+=sample(label,r.inputs[k][i],r.history[k][j].output[i],c[5],['recursive','single'].includes(k)?r.target[i]:c[5]);
 }
 get('scores').innerHTML=s+'</table>';get('vectors').innerHTML=p;
}
for(const id of ['step','trial','clip'])get(id).onchange=draw;
draw();
