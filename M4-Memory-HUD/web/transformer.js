'use strict';
// Software events come from transformer.c. Guided time is a separate replay clock.
const transformerView=(()=>{
 const roles={X:'Input',W:'Weights',Q:'Queries',K:'Key cache',V:'Value cache',S:'Scores',A:'Attention',Y:'Output'};
 const labels={init:'Initialize',Q:'Project queries',K:'Write keys',V:'Write values',score:'Score keys',softmax:'Mask & exponentiate',mix:'Mix values',norm:'Normalize',out:'Project output',residual:'Add input',check:'Verify output'};
 const formulas={
    Q:'X × Wq → Q',K:'X × Wk → K',V:'X × Wv → V',out:'A × Wo → Y',score:'Q × Kᵀ / √128 → S',
    softmax:'exp(S − row max) → S',mix:'S × V → A',norm:'A / row sum → A',residual:'Y + X → Y'
 };
 const attention=['score','softmax','mix','norm'];
 let ready,first,score,n,d,b,cached,totals;
 // Vector dumps are outside the measured passes. Keep the captured bits
 // alongside the float values so that the display requires no rounding.
 let vectors,indices;
 function vector([code,stamp,name,r,c,hex]){
   if(!['Q','K'].includes(name)||!/^[0-9a-f]{1024}$/.test(hex))throw Error('Malformed FP32 vector');
   const bits=Uint32Array.from(hex.match(/.{8}/g),word=>parseInt(word,16));
   vectors.set([name,r,c].join(),{bits,values:new Float32Array(bits.buffer)});
 }
 function showPair(){
   const r=+$('keyPick').value,c=+$('headPick').value;
   const i=indices.get([r,c].join());
   go(i,false);
   const e=historyList[i],a=vectors.get(['Q',n,c].join()),z=vectors.get(['K',r,c].join());
   const products=Array.from(a.values,(v,j)=>v*z.values[j]);
   const peak=Math.max(...products.map(Math.abs))||1;
   set('scoreRows','Q row '+fmt(n)+'  ×  K row '+fmt(r)+'  ·  columns '+range(c,128));
   const cells=products.map((v,j)=>{
     const cell=el('button','dot');
     cell.title='Component '+j+' · '+v.toPrecision(7);
     cell.setAttribute('aria-label',cell.title);
     cell.style.background=(v<0?'#fb927d':'#61e2d4')+Math.round(50+205*Math.sqrt(Math.abs(v)/peak)).toString(16);
     cell.tabIndex=-1;
     cell.onclick=()=>{$('channel').value=j;component()};
     return cell;
   });
   $('dotCells').replaceChildren(...cells);
   function component(){
      const j=+$('channel').value;
      cells.forEach((cell,k)=>cell.classList.toggle('current',j===k));
      for(const [key,src,t] of [['q',a,e.tiles[0]],['k',z,e.tiles[1]]]){
        set(key+'Text',t.m.name+'['+t.r+', '+(c+j)+']  =  '+src.values[j].toPrecision(8)+'   ·   '+hex(t.m,t.r,c+j));
        const binary=src.bits[j].toString(2).padStart(32,'0');
        $(key+'Bits').replaceChildren(...Array.from(binary,(bit,k)=>el('span',(k===0?'sign':k<9?'exp':'frac')+(bit==='1'?' on':''),bit)));
      }
      set('product','Product '+(j+1)+' of 128   =   '+products[j].toPrecision(9));
   }
   $('channel').oninput=component;component();
   const sum=products.reduce((a,x)=>a+x,0),ref=sum/Math.sqrt(128);
   set('equation','Σ products  /  √128   =   '+ref.toPrecision(9));
   set('scoreResult','Recorded S[0, 0]  =  '+e.probe.toPrecision(9)+'   ·   Δ '+Math.abs(ref-e.probe).toExponential(1));
 }
 function inspect(){
   const key=isDecode()?cur?.context?.[1]:null;
   const heads=$('headPick'),keys=$('keyPick');
   heads.replaceChildren();keys.replaceChildren();
   for(let c=0;c<d;c+=128)heads.add(new Option('Head '+(c/128+1),c));
   for(let j=0;j<=n;j+=b)keys.add(new Option('Row '+fmt(j),j));
   heads.value=key?.c??0;keys.value=key?.r??0;
   heads.onchange=keys.onchange=showPair;
   showPair();$('scoreView').showModal();
 }
 function reset(){
   vectors=new Map();indices=new Map();$('scoreView').close();
   $('inspect').disabled=true;
   first=new Map();ready=false;score=null;n=d=b=0;cached={K:0,V:0};totals={pre:0,dec:0};
   $('guided').hidden=$('qkvPanel').hidden=true;
   document.body.classList.remove('qkv');
 }
 function record(e,i){
   if(e.code==='B'){
      document.body.classList.add('qkv');$('qkvPanel').hidden=false;
   }
   if(e.code==='M'){
      const m=e.live.at(-1);
      if(e.phase==='X'){n=m.rows-1;d=m.cols}
      if(e.phase==='S')b=m.rows;
   }
   if(e.code!=='T')return;
   const [pass,step]=e.phase.split('.');
   if(!first.has(e.phase))first.set(e.phase,i);
   if(step==='score')score=e;
   if(attention.includes(step))e.context=score?.tiles;
   if(e.phase==='dec.score')indices.set([e.tiles[1].r,e.tiles[1].c].join(),i);
   if(step==='K'||step==='V'){
      const dst=e.tiles.at(-1);
      cached[step]=dst.r*d+dst.h*(dst.c+dst.w);
   }
   e.keys=cached.K;e.values=cached.V;
   if(step){
     e.read=e.write=0;
     for(const {h,w,op,m} of e.tiles){
        if(op.includes('R'))e.read+=h*w*m.size;
        if(op.includes('W'))e.write+=h*w*m.size;
     }
     totals[pass]+=e.read+e.write;
   }
 }
 function prepare(){
   if(!first.has('dec.residual')||!first.has('pre.Q'))return;
   // Preserve the relative timestamps within each group. Give short projections
   // and the one-row decode pass enough screen time to follow.
   const events=historyList;
   const groups=[[0,1200]];
   for(const pass of ['pre','dec']){
     for(const key of ['Q','K','V','score','out','residual']){
       const i=first.get(pass+'.'+key);
       if(key==='score'){
         // Hold the first score, exponential and weighted value long enough
         // to read. The prefill's very first block also finishes a head.
         const count=pass==='pre'?4:3;
         for(let j=0;j<count;j++)groups.push([i+j,1000]);
         groups.push([i+count,6500]);
       }else groups.push([i,key==='residual'?800:1200]);
     }
   }
   groups.push([lastOp+1,1000],[events.length,0]);
   let clock=0;
   for(let k=0;k<groups.length-1;k++){
      const [lo,ms]=groups[k],hi=groups[k+1][0];
      if(lo==null||hi==null||hi<=lo)return;
      const t0=events[lo].t,span=(events[hi]?.t??events.at(-1).t)-t0;
      for(let i=lo;i<hi;i++){
         const f=span>0?(events[i].t-t0)/span:(i-lo)/(hi-lo);
         // Coalesce the fast attention sweep to eight visual updates per
         // second. Stepping still visits every software event.
         const coarse=events[lo].context&&hi-lo>1;
         events[i].guided=clock+(coarse?Math.floor(f*ms/125)*125:f*ms)*1000;
      }
      clock+=ms*1000;
   }
   $('guided').hidden=false;ready=true;
   $('inspect').disabled=indices.size===0||vectors.size!==indices.size+d/128;
 }
 function go(i,animate){
   if(i==null)return;
   if(pinned)pin(pinned);
   stopAt(i);
   if(animate)play();
 }
 function start(){
   $('speed').value='guide';rate=0;
   const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
   go(reduced?first.get('pre.score'):0,!reduced);
 }
 const isDecode=()=>cur?.phase?.startsWith('dec.')||pos>lastOp&&first.has('dec.Q');
 function bind(){
   reset();
   $('inspect').onclick=inspect;
   $('prefill').onclick=()=>go(first.get('pre.Q'),true);
   $('decode').onclick=()=>go(first.get('dec.Q'),true);
   for(const button of $('stages').children)button.onclick=()=>{
      go(first.get((isDecode()?'dec.':'pre.')+button.dataset.step),false);
   };
 }
 function render(){
   const dec=isDecode(),pass=dec?'dec':'pre';
   const step=cur?.phase?.split('.')[1];
   const title=labels[step]||labels[cur?.phase];
   if(title)set('now',(step?(dec?'Decode':'Prefill'):'QKV')+'  /  '+title);
   set('model',fmt(n)+' tokens  ·  '+fmt(d)+' wide  ·  '+(d/128)+' heads  ·  FP32');
   if(!step||!ready)set('rate','');
   for(const [id,key] of [['prefill','pre'],['decode','dec']]){
      const lo=historyList[first.get(key+'.Q')];
      const hi=historyList[key==='pre'?first.get('dec.Q'):lastOp];
      const done=ready&&lo&&hi;
      const us=done?(key==='pre'?hi.t:hi.endT)-lo.t:0;
      press(id,key===pass);$(id).disabled=!lo;
      set(id,(id==='prefill'?'Prefill':'Decode')+(done?'  ·  '+(us/1000).toFixed(us>=100000?0:2)+' ms':''));
      if(step&&done&&pass===key&&us>0)set('rate',(dec?'Decode':'Prefill')+'  ·  '+(totals[key]/(us*1000)).toFixed(2)+' GB/s logical I/O');
      if(done)$(id).title=bytes(totals[key])+' logical tile I/O · '+fmt(Math.round(totals[key]*1e6/us))+' B/s traced';
   }
   for(const btn of $('stages').children){
      const key=btn.dataset.step;
      btn.disabled=!first.has(pass+'.'+key);
      btn.setAttribute('aria-pressed',String(key===step));
   }
   const target=step==='softmax'?cur.tiles[0]:cur?.tiles.at(-1);
   const probe=cur?.probe;
   const math=step==='mix'&&target.op==='RW'?'A + S × V → A':formulas[step];
   set('operation',step?math:(title||(cur?.code==='H'?'Matrices allocated':cur?.code==='E'?'Matrices released':'Buffer lifetime')));
   if(target&&step){
      const {m,r,c}=target;
      set('sample',m.name+'['+r+', '+c+']  '+(probe==null?'in progress':'= '+probe.toPrecision(7)));
      $('sample').style.color=m.shade;
      $('sample').title='First output after the tile · '+(probe==null?'…':probe.toPrecision(9));
      set('tileOffset',(m.relative?'Offset ':'Virtual ')+hex(m,r,c)+(probe==null?'':'   ·   '+fmt(cur.endT-cur.t)+' µs traced'));
      set('io',bytes(cur.read)+' read   /   '+bytes(cur.write)+' written  ·  logical');
   }else{
      $('sample').style.color='';
      set('sample',target?target.m.name+'  ·  '+target.h+' × '+target.w:'');
      set('tileOffset',cur?.code==='H'?'Computation complete':'');
      set('io','');
   }
 }
 function tile(t,x){
    const {m,op,h,w,r,c}=t,color=m.shade;
    word(fx,x,263,m.name+'   '+op,23,color,650);
    const y=289,width=120,height=78;
    rect(fx,x-width/2,y,width,height,color+'27',4);
    for(let a=1;a<8;a++){
      rect(fx,x-width/2+a*width/8,y,1,height,color+'36');
      rect(fx,x-width/2,y+a*height/8,width,1,color+'36');
    }
    const dx=Math.max(4,width*w/m.cols),dy=Math.max(4,height*h/m.rows);
    rect(fx,x-width/2+Math.min(width-dx,width*c/m.cols),y+Math.min(height-dy,height*r/m.rows),dx,dy,color,1);
    word(fx,x,392,h+' × '+w,21,'#e5eff4',550,146);
 }
 function paint(){
    if(!cur)return;
    const {tiles,phase,context,code}=cur,step=phase?.split('.')[1];
    const dec=isDecode(),q=context?.[0],kv=context?.[1];
    let tag=dec?'DECODE':'PREFILL';
    if(q)tag+='   /   HEAD '+(1+q.c/128)+' OF '+d/128;
    if(!step)tag=code==='M'?'ALLOCATE  /  '+phase:code==='F'?'RELEASE  /  '+phase:'QKV  /  '+(labels[phase]||'Buffer lifetime').toUpperCase();
    rect(fx,625,150,550,306,'#08161efc',10);
    fx.strokeStyle='#52707b';fx.lineWidth=2;fx.strokeRect(627,152,546,302);
    word(fx,900,182,tag,21,'#81e8d8',650,497);
    const formula=step==='mix'&&tiles[2].op==='RW'?'A + S × V → A':step?formulas[step]:phase==='init'?'Seed '+tiles[0].m.name:'Registered memory';
    word(fx,900,222,formula,31,'#f4fafb',620,480);
    const spacing=173;
    tiles.forEach((t,i)=>tile(t,900+(i-(tiles.length-1)/2)*spacing));
    if(tiles.length===3){
       word(fx,814,328,'×',31);word(fx,986,328,'→',30);
    }else if(step==='residual')word(fx,900,328,'+',32);
    if(!tiles.length)word(fx,900,320,bytes(nbytes),46,'#fff',600);
    const src=q||tiles[0];
    if(src)word(fx,900,430,step&&dec?'New token  '+fmt(n+1):src.m.name+' rows  '+range(src.r,src.h),20,'#bfd8e1');
    if(!b||code!=='T'||phase==='check')return;
    const total=n+1;
    const scanning=kv&&step!=='norm';
    const label=scanning?'KV rows  '+range(kv.r,kv.h)+'   /   '+fmt(total)+' slots':
       'K + V written   ·   '+bytes((cur.keys+cur.values)*4)+'   /   '+bytes(total*d*8);
    rect(fx,538,1153,724,122,'#0c2027',8);
    word(fx,900,1180,label,22,'#e4edef',600);
    for(let j=0;j<total;j+=b){
       const width=676/Math.ceil(total/b),x=562+width*j/b,w=width;
       const lit=scanning&&kv.r===j;
       for(let line=0;line<2;line++){
         const y=1205+line*13;
         rect(fx,x,y,w-1,10,'#293d46');
         const full=(line?cur.values:cur.keys)/d;
         const filled=clamp((full-j)/Math.min(b,total-j),0,1);
         rect(fx,x,y,(w-1)*filled,10,lit?'#ffffff':line?'#fb8b97':'#c3a1ff');
       }
    }
    word(fx,900,1253,'K + V    /    '+b+' ROWS PER BLOCK + 1 TOKEN    /    MODELED ROUTES',17,'#9fbcc1',520,680);
 }
 return {vector,bind,record,reset,prepare,start,render,paint,roles,get ready(){return ready},get visible(){return kernel==='transformer'}};
})();

