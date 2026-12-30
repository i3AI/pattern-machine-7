// Run the embedded inference code against all saved novel-texture conditions.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/report.html','utf8');
const elements={};
for (const [,id] of html.matchAll(/ id="([^"]+)"/g)){
  assert(!elements[id],id);
  elements[id]={value:'0',selectedIndex:0,querySelectorAll:()=>[]};
}
const document={getElementById:id=>elements[id],querySelectorAll:()=>[]};
const context=vm.createContext({document,location:{}});
for(const [id,value] of Object.entries({seed:1,probe:1,gain:3,query:3,metric:'new',curve:'all'}))elements[id].value=value;
vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);
const {rows,models}=vm.runInContext('DATA',context);
assert.equal(rows.length,10);
for(const [i,r] of rows.entries()){
  assert.equal(i,2*r.seed+Number(r.binary));
  for(const blind of [0,1]){
    let hits=0,nll=0,n=0;
    for(let t=0;t<16;t++)for(let g=1;g<=4;g++)for(let p of [-1,1])for(let q=0;q<4;q++){
      const {best,probs}=context.infer(models[i],r.binary,t,g,p,q,blind);
      const target=8+g*[-2,-1,1,2][q];
      hits+=Number(best===target);nll-=Math.log(probs[target]);n++;
    }
    const expected=r[blind?'blind':'new'];
    assert.equal(hits/n,expected.accuracy);
    assert(Math.abs(nll/n-expected.nll)<1e-8);
  }
}
for(const m of ['new','held','seen','blind','triplet','opposite_probe_triplet','blindLoss','newLoss']){
  elements.metric.value=m;context.scores();assert(!/NaN|undefined/.test(elements.scores.innerHTML));
}
for(let i=0;i<5;i++){
  elements.matrixSeed.value=i;context.matrix();elements.curve.value=i;
  for(const v of [0,1]){elements.score.selectedIndex=v;context.curve();assert(!elements.plot.innerHTML.includes('NaN'))}
}
for(const id of ['fail','missing','reset','inspect'])elements[id].onclick();
console.log('10,240 predictions matched aggregate accuracy and NLL. Report logic passed in a stub DOM.');
