const $=id=>document.getElementById(id), val=id=>Number($(id).value);
const colors=['#006e6a','#b84425'], names=['Continuous','Two bits'];
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const pct=n=>(100*n).toFixed(2)+'%';
const rect=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`;
const text=(x,y,s,c='#122e38',size=14,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" font-family="monospace" font-size="${size}" fill="${c}">${s}</text>`;
$('texture').innerHTML=Array.from({length:16},(_,i)=>'<option value="'+i+'">'+(i+1)+'</option>').join('');
function infer(model,binary,t,g,p,q,blind){
  const {textures,params}=model;
  function frame(shift){
    const f=Array(65).fill(0);
    textures[t].flat().forEach((v,i)=>f[13*Math.floor(i/5)+4+i%5+shift]=v);
    return f;
  }
  const frames=[frame(0),frame(blind?0:p*g)];
  function layer(x,i,activate){
    const y=params[i+1].slice();
    x.forEach((a,j)=>params[i][j].forEach((w,k)=>y[k]+=a*w));
    return y.map(activate);
  }
  const relu=x=>Math.max(0,x);
  const h=layer([...frames.flat(),p],0,relu);
  const z=layer(h,2,x=>binary?(x>=0?1:-1):Math.tanh(x));
  const f=layer([...z,...[0,1,2,3].map(i=>Number(i===q))],4,relu);
  const logits=layer(f,6,x=>x),exps=logits.map(x=>Math.exp(x-Math.max(...logits)));
  const sum=exps.reduce((a,b)=>a+b,0);
  return {frames,z,probs:exps.map(x=>x/sum),best:logits.indexOf(Math.max(...logits))};
}
function trial(){
  const s=val('seed'),t=val('texture'),g=val('gain'),p=val('probe'),q=val('query'),blind=val('blind');
  const target=8+g*[-2,-1,1,2][q];
  const preds=[0,1].map(b=>infer(DATA.models[2*s+b],b,t,g,p,q,blind));
  let scene='';
  preds[0].frames.forEach((frame,j)=>{
    scene+=text(23,34+j*110,j?(blind?'Repeated':'Observed'):'Initial','#c8e8e2',16,'start');
    frame.forEach((v,i)=>scene+=rect(140+i%13*27,15+j*110+Math.floor(i/13)*19,25,17,v?'rgb('+[255,164,110].map(x=>Math.round(x*v)).join(',')+')':'#284751'));
  });
  scene+=text(23,238,'Final position after reset','#c8e8e2',14,'start');
  let graph='';
  for(let i=0;i<=16;i++){
    const x=41+i*26;
    scene+=rect(24+i*28,248,25,6,i===target?'#ff946d':'#628087')+text(36+i*28,275,i,i===target?'#ffbb9b':'#d6e8e8',13);
    if(i===target)graph+=rect(x-12,9,24,194,'#ffebc9');
    graph+=text(x,221,i,'#132f38',13);
    preds.forEach(({probs},b)=>graph+='<g><title>'+names[b]+' · '+i+' · '+pct(probs[i])+'</title>'+rect(x-10+b*10,202-186*probs[i],9,186*probs[i],colors[b])+'</g>');
  }
  for(let i=0;i<=2;i++)graph+=rect(29,202-i*93,446,1,'#9eb5ae')+text(25,206-i*93,i*50,'#51666a',12,'end');
  $('trial').innerHTML=scene;$('forecast').innerHTML=graph;
  $('truth').textContent='Correct position '+target+' (gold). '+(blind?'The second picture is hidden. Change the gain to see why the predictions stay fixed.':'The cart starts the second push at position 8.');
  $('live').innerHTML=preds.map(({best,z,probs},b)=>{
    const code=b?z.map(x=>+(x>0)).join(''):'('+z.map(x=>x.toFixed(3)).join(', ')+')';
    return '<div><span class="tag">'+names[b]+' · '+(best===target?'Hit':'Miss')+'</span><strong>Position '+best+' · '+pct(probs[best])+'</strong>Code '+code+'<br>Probability assigned to the correct position '+pct(probs[target])+'</div>';
  }).join('');
  $('full-output').innerHTML='<div class="scroll"><table><tr><th>Position</th><th>Continuous</th><th>Two bits</th></tr>'+preds[0].probs.map((_,j)=>'<tr><td>'+j+(j===target?' · observed':'')+'</td>'+preds.map(r=>'<td>'+pct(r.probs[j])+'</td>').join('')+'</tr>').join('')+'</table></div>';
}
function preset(s,blind=0){
  Object.entries({seed:s,texture:0,gain:3,probe:1,query:3,blind}).forEach(([k,v])=>$(k).value=v);
  trial();
}
$('fail').onclick=()=>preset(0);
$('missing').onclick=()=>{$('blind').value=1;trial()};
$('reset').onclick=()=>preset(1);
document.querySelectorAll('#lab select').forEach(el=>el.onchange=trial);
const definitions={
  new:'16 previously new paint patterns, each crossed with every gain.',
  held:'One withheld gain per familiar texture. The other three appeared during training.',
  seen:'Familiar textures paired with gains available in training.',
  triplet:'How often is a different texture with the same gain closer in code space than the same texture with a different gain? Ties receive half credit.',
  opposite_probe_triplet:'The same cart with the opposite first push should be closer than a different gain under the original push. Ties receive half credit.',
  blind:'Repeating the initial frame hides the gain. Accuracy must be 25% on this balanced set.',
  blindLoss:'Lower is better. Given the query alone, equal probability on the four possible outcomes costs 1.386 nats.',
  newLoss:'Mean negative log probability assigned to the true landing sensor, in nats. Lower is better.'
};
function scores(){
  const m=$('metric').value,loss=m.endsWith('Loss');
  const values=DATA.rows.map(r=>loss?r[m.slice(0,-4)].nll:(r[m].accuracy??r[m]));
  const format=x=>loss?x.toFixed(3):pct(x);
  let out='<table><thead><tr><th>Seed</th><th>Continuous</th><th>Two bits</th></tr></thead><tbody>';
  for(let i=0;i<=5;i++){
    const nums=[0,1].map(b=>i===5?avg(values.filter((_,j)=>j%2===b)):values[i*2+b]);
    out+='<tr class="'+(i===5?'focus':'')+'"><td>'+(i===5?'Mean':'<button data-seed="'+i+'">'+i+' ↑</button>')+'</td>'+nums.map(n=>'<td>'+format(n)+'</td>').join('')+'</tr>';
  }
  $('scores').innerHTML=out+'</tbody></table>';
  $('definition').textContent=definitions[m]+' Select a seed to try it above.';
  document.querySelectorAll('[data-seed]').forEach(b=>b.onclick=()=>{preset(b.dataset.seed);location.hash='lab'});
}
function curve(){
  const loss=$('score').selectedIndex;
  const series=[0,1].map(b=>{
    const runs=DATA.rows.filter(r=>+r.binary===b&&($('curve').value==='all'||r.seed===val('curve')));
    return Array.from({length:10},(_,i)=>avg(runs.map(r=>r.stream_acc_nll_per_200_batches[i][loss])));
  });
  const max=loss?Math.ceil(Math.max(...series.flat())*4)/4:1;
  const fmt=v=>loss?v.toFixed(3):pct(v);
  let svg='';
  for(let i=0;i<=4;i++)svg+=rect(64,201-i*45,402,1,'#ccd8d3')+text(55,205-i*45,loss?(max*i/4).toFixed(2):i*25+'%','#51666a',13,'end');
  for(let i=0;i<10;i++)if(i%2||!i)svg+=text(65+i*44,222,(i+1)*200,'#51666a',13);
  svg+=text(260,246,'Batch','#51666a',13);
  series.forEach((a,b)=>{
    const points=a.map((v,i)=>[65+i*44,201-180*v/max]);
    svg+='<polyline fill="none" stroke-width="2.5" stroke="'+colors[b]+'" points="'+points.join(' ')+'" '+(b?'stroke-dasharray="6 4"':'')+'/>';
    points.forEach(([x,y],i)=>{
      const tip=names[b]+', batch '+200*(i+1)+', '+fmt(a[i]);
      svg+='<g tabindex="0" aria-label="'+tip+'"><title>'+tip+'</title>'+(b?rect(x-3,y-3,6,6,colors[b]):'<circle cx="'+x+'" cy="'+y+'" r="5" fill="'+colors[b]+'"/>')+'</g>';
    });
  });
  $('plot').innerHTML=svg;
  $('plot').querySelectorAll('g').forEach(g=>g.onfocus=g.onmouseenter=()=>$('curveValue').textContent=g.getAttribute('aria-label'));
  $('curveValue').textContent='Final window · '+series.map(a=>fmt(a[9])).join(' / ');
}
function matrix(){
  const i=val('matrixSeed'),r=DATA.rows[2*i+1],counts=r.code_counts_by_gain;
  $('matrix').innerHTML='<table><tr><th>Gain</th><th>00</th><th>01</th><th>10</th><th>11</th></tr>'+counts.map((row,j)=>'<tr><th>'+ (j+1)+'</th>'+row.map(n=>'<td style="background:rgba(0,110,106,'+n/32+');color:'+(n>16?'white':'#132f38')+'">'+n+'</td>').join('')+'</tr>').join('')+'</table>';
  $('explain').textContent='Seed '+i+' · '+pct(r.new.accuracy)+' accuracy on new paint patterns, '+pct(r.triplet)+' grouping. '+(i===0?'One code is unused. The decoder cannot separate gains 3 and 4.':counts.every(row=>row.includes(32))?'Each behavior has its own code.':'A few observations fall into a different code.');
}
$('inspect').onclick=()=>{preset(val('matrixSeed'));location.hash='lab'};
$('metric').onchange=scores;$('matrixSeed').onchange=matrix;
$('curve').onchange=$('score').onchange=curve;
trial();scores();curve();matrix();
