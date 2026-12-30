const el=id=>document.getElementById(id), pct=x=>(x*100).toFixed(2)+'%';
const pass=r=>r.visible.accuracy>=.95&&r.visible.tv<=.05&&r.masked.tv<=.1;
function draw(){
 const full=el('full').selectedIndex,missing=el('missing').selectedIndex;
 const c=['raw','blank','shift','both'][2*full+missing];
 const rows=DATA.rows.filter(r=>r.mode===el('model').value&&r.condition===c);
 let svg='<rect width="700" height="150" rx="6" fill="#122e38"/>';
 function text(x,y,t){svg+='<text x="'+x+'" y="'+y+'" fill="white" font-size="19">'+t+'</text>'}
 function image(x,y,pos){
  for(let i=0;i<13;i++)for(let j=0;j<5;j++){
   const color=Math.abs(i-pos)<3?['#ff9674','#ffbe89','#b65534'][(i-pos+4+j*j)%3]:'#30505a';
   svg+='<rect x="'+(x+i*15)+'" y="'+(y+j*10)+'" width="14" height="9" fill="'+color+'"/>';
  }
 }
 text(18,45,'Complete trial');text(18,116,'Incomplete trial');
 if(full)text(230,45,'Moved 3 spaces right');else{image(220,12,4);image(460,12,7)}
 text(225,116,'Missing');if(missing)text(465,116,'Removed');else image(460,83,7);
 el('example').innerHTML=svg;
 el('stats').innerHTML='<h3>'+rows.filter(pass).length+' of 5 runs passed</h3>';
 el('scores').innerHTML='<table><tr><th>Run</th><th>Correct when complete</th><th>Complete error</th><th>Incomplete error</th><th>Result</th></tr>'+rows.map(r=>'<tr><td>'+r.seed+'</td><td>'+pct(r.visible.accuracy)+'</td><td>'+pct(r.visible.tv)+'</td><td>'+pct(r.masked.tv)+'</td><td style="color:'+(pass(r)?'#006e6a':'#b84425')+'">'+(pass(r)?'Pass':'Miss')+'</td></tr>').join('')+'</table>';
}
for(const id of ['full','missing','model'])el(id).onchange=draw;
draw();
