'use strict';
// Each sample covers one mapping. Only use observations available at the
// cursor's timestamp. Neither a tile nor an allocation implies residency.
const pageView=(()=>{
 let size,ram,rows,visible,selected,index,holding,holdStart;
 function view(on,hw=false){
    visible=on;
    $('hardware').hidden=!hw;
    $('memory').hidden=!on||hw;
    press('trafficView',hw);
    for(const id of ['art','scales','routes'])$(id).hidden=on;
    document.querySelector('.key').hidden=on;
    press('residentView',on&&!hw);press('diagramView',!on);
    document.body.classList.toggle('pages',on);
    pinned=null;drawn=null;dirty=true;$('hover').hidden=true;
    if(!on)resize();
 }
 function reset(){
    hardware.reset();holdStart=null;ram=size=index=0;selected=null;rows=[];holding=false;
    $('views').hidden=true;view(false);
 }
 function ingest([code,t,name,begin,encoded]){
    if(code==='G'){
       size=+name;ram=+begin;
       if(!Number.isSafeInteger(size)||size<4096||size>65536||(size&(size-1))||!Number.isSafeInteger(ram)||ram<0)throw Error('Invalid page metadata');
       $('views').hidden=false;view(true,true);return;
    }
    const m=live.find(m=>m.name===name);
    if(!size||!m||m.ptr%BigInt(size)||+begin>+t)throw Error('Invalid page scan');
    const history=m.scans??=[];
    const count=Math.ceil(m.len/size);
    let data=null;
    if(encoded==='='){
       data=history.at(-1)?.data;
       if(!data)throw Error('Missing first page sample');
    }else if(encoded!=='?'){
       if(encoded.length!==Math.ceil(count/4)||!/^[0-9a-f]+$/.test(encoded))throw Error('Invalid residency bitmap');
       const bits=new Uint8Array(count);
       let resident=0;
       for(let i=0;i<count;i++){
          bits[i]=(parseInt(encoded[i>>2],16)>>(i%4))&1;
          resident+=bits[i];
       }
       data={bits,resident};
    }
    history.push({start:+begin,end:+t,data});
 }
 function at(m,when){
    const a=m.scans;
    if(!a)return null;
    let lo=0,hi=a.length;
    while(lo<hi){const j=(lo+hi)>>1;if(a[j].end<=when)lo=j+1;else hi=j}
    return a[lo-1];
 }
 function select(m,i){
    selected=m;index=clamp(i,0,Math.ceil(m.len/size)-1);
    dirty=true;
 }
 function bind(){
    reset();
    $('trafficView').onclick=()=>view(true,true);
    $('residentView').onclick=()=>view(true);
    $('diagramView').onclick=()=>view(false);
    $('pageBack').onclick=()=>select(selected,index-1);
    $('pageForward').onclick=()=>select(selected,index+1);
    $('matrixPick').onchange=e=>select(rows[e.target.selectedIndex].m,0);
    $('pageIndex').onchange=e=>select(selected,Math.floor(+e.target.value||0));
 }
 function address(m,off){
    return (m.relative?'+0x':'0x')+(m.ptr+BigInt(off)).toString(16);
 }
 function pageText(m,i){
    const start=i*size,end=Math.min(m.len,start+size);
    const coords=offset=>{
       const k=Math.floor(offset/m.size);
       return m.name+'['+Math.floor(k/m.ld)+', '+k%m.ld+']';
    };
    return coords(start)+' … '+coords(end-1)+'  ·  '+bytes(end-start)+' of '+bytes(size);
 }
 function grid(ms){
    $('pageRows').replaceChildren();$('matrixPick').replaceChildren();
    const sorted=[...ms].sort((a,b)=>a.ptr<b.ptr?-1:a.ptr>b.ptr?1:0);
    const total=ms.reduce((n,m)=>n+Math.ceil(m.len/size),0);
    const cols=total>24576?512:256;
    rows=sorted.map(m=>{
       const count=Math.ceil(m.len/size);
       const line=el('div','vmRow'),name=el('button','vmName'),map=el('canvas','bitmap'),num=el('div','vmNum'),stat=el('span','');
       name.append(el('b','',m.name+'  ·  '+transformerView.roles[m.name]),el('small','',m.relative?bytes(m.len):address(m,0)));
       name.onclick=()=>select(m,0);
       name.title='Select '+m.name+' · '+bytes(m.len)+' payload';
       map.width=cols*4;map.height=4*Math.ceil(count/cols);
       map.setAttribute('aria-label',m.name+' · '+count+' virtual pages');
       map.style.height=clamp(3.9*Math.ceil(count/cols),5,134)+'px';
       const stats=el('div','vmStats');stats.append(num,stat);
       line.style.setProperty('--tint',m.shade);
       line.style.flexGrow=Math.max(4,Math.ceil(count/cols));
       line.append(name,map,stats);$('pageRows').append(line);
       $('matrixPick').add(new Option(m.name,m.name));
       const row={m,count,cols,line,map,num,stat,ctx:map.getContext('2d')};
       function cell(e){
          const box=map.getBoundingClientRect();
          const x=Math.floor((e.clientX-box.left)/box.width*cols);
          const y=Math.floor((e.clientY-box.top)/box.height*(map.height/4));
          return y*cols+x;
       }
       map.onclick=e=>{const i=cell(e);if(i<count)select(m,i)};
       map.onpointerleave=()=>$('hover').hidden=true;
       map.onpointermove=e=>{
          const i=cell(e),tip=$('hover');
          tip.hidden=i>=count;
          if(tip.hidden)return;
          const bit=row.scan?.data?.bits[i];
          tip.textContent=`${m.name}  /  Page ${fmt(i)}   ·   ${bit==null?'Unknown':bit?'Resident':'Nonresident'}\n${address(m,i*size)}\n${pageText(m,i)}`;
          tip.style.left=clamp(e.clientX+14,4,innerWidth-tip.offsetWidth-8)+'px';
          tip.style.top=clamp(e.clientY+14,4,innerHeight-tip.offsetHeight-8)+'px';
       };
       return row;
    });
    if(!ms.includes(selected)){selected=ms.find(m=>m.name==='K')||ms[0];index=0}
    if(!ms.length)$('pageRows').append(el('div','vmEmpty',ended?'All matrix mappings released':'Waiting for mappings…'));
 }
 function bitmap(row){
    const {m,count,line,ctx,map,cols,scan,num,stat}=row;
    const data=scan?.data,t=region(m),pin=m===selected?index:-1;
    line.classList.toggle('chosen',pin>=0);
    if(row.drawn&&row.drawn.data===data&&row.drawn.t===t&&row.drawn.pin===pin)return;
    row.drawn={data,t,pin};
    num.textContent=(data?fmt(data.resident):'—')+' / '+fmt(count);
    stat.textContent=t?t.op+'  ·  '+bytes(t.h*t.w*m.size):data?bytes(data.resident*size):'Unknown';
    stat.classList.toggle('touch',!!t);
    ctx.clearRect(0,0,map.width,map.height);
    for(let j=0;j<count;j++){
       ctx.fillStyle=!data?'#20242b':data.bits[j]?m.shade:'#354652';
       ctx.fillRect(j%cols*4,Math.floor(j/cols)*4,3,3);
    }
    // Mark only those pages intersecting the declared rectangle. Strided
    // rows can leave intervening pages untouched.
    if(t){
       ctx.fillStyle='#fff';
       let last=-1;
       for(let r=t.r;r<t.r+t.h;r++){
          const off=(r*m.ld+t.c)*m.size;
          const end=Math.floor((off+t.w*m.size-1)/size);
          for(let j=Math.max(last+1,Math.floor(off/size));j<=end;j++)
             ctx.fillRect(j%cols*4,Math.floor(j/cols)*4,4,2);
          last=end;
       }
    }
    if(pin>=0){
       const x=pin%cols*4,y=Math.floor(pin/cols)*4;
       ctx.fillStyle='#ffb758';ctx.fillRect(x,y,4,4);
       ctx.strokeStyle='#ffb758';ctx.lineWidth=1.5;ctx.strokeRect(x-3,y-3,10,10);
    }
 }
 function detail(){
    $('pageDetail').hidden=!selected;
    if(!selected)return;
    const {m,scan,count}=rows.find(row=>row.m===selected);
    $('matrixPick').value=m.name;
    if(document.activeElement!==$('pageIndex'))$('pageIndex').value=index;
    $('pageIndex').max=count-1;
    $('pageBack').disabled=index===0;$('pageForward').disabled=index===count-1;
    const state=!scan?.data?'Unknown':scan.data.bits[index]?'Resident':'Nonresident';
    set('pageStatus',state+(scan?'  ·  '+(scan.end/1e6).toFixed(4)+' s':''));
    set('pageRange',(m.relative?'Offset  ':'Virtual  ')+address(m,index*size)+' … '+address(m,(index+1)*size-1));
    set('coordinates',pageText(m,index));
 }
 function draw(ms){
    if(rows.source!==ms){grid(ms);rows.source=ms}
    const hw=!$('hardware').hidden;
    const now=active&&following&&connected;
    const when=now?Infinity:cur?.t??0;
    let resident=0,total=0,unknown=0,stamp=0;
    for(const row of rows){
       const scan=row.scan=at(row.m,when);
       total+=row.count;
       if(scan?.data)resident+=scan.data.resident;else unknown+=row.count;
       stamp=Math.max(stamp,scan?.end??0);
       if(!hw)bitmap(row);
    }
    if(hw){hardware.draw(ms,when,ram,resident*size,unknown,selected);return}
    const share=ram?resident*size*100/ram:null;
    set('residentSize',(unknown?'≥ ':'')+bytes(resident*size));
    set('ramShare',ram?(unknown?'≥ ':'')+share.toFixed(3)+'% of RAM':'');
    set('physicalCapacity',ram?bytes(ram)+' installed':'RAM size unavailable');
    $('usedRam').style.width=(share||0)+'%';
    set('mappedSize',bytes(nbytes)+' payload   ·   '+bytes(total*size)+' mapped');
    set('residentCount',fmt(resident)+' / '+fmt(total)+' pages'+(unknown?' · '+fmt(unknown)+' unknown':''));
    set('pageTitle',bytes(size)+' per cell  /  '+(offline?'Buffer offsets':'Virtual pages'));
    set('sampleClock',stamp?'Latest scan  '+(stamp/1e6).toFixed(3)+' s':ended&&!ms.length?'No mappings':'Awaiting page data');
    set('captureState',now?'PID '+pid+'  ·  '+(holding?'Live hold · 2 Hz':'Sampling'):offline?'Recorded on M4 Pro':!connected?'Disconnected · last capture':ended&&!ms.length?'Unmapped':active?'Historical sample':'Recorded sample');
    detail();
 }
 function controls(){
    if(holding&&active&&following&&cur?.code==='H'){
       const s=Math.max(0,300-Math.floor((cur.t-holdStart)/1e6));
       set('now','Auto-release in '+Math.floor(s/60)+'m '+s%60+'s');
       set('clock',(cur.t/1e6).toFixed(2)+' s');
    }
    if(!active&&!ended&&!offline&&historyList.length)set('captureState','Stopped · last sample');
 }
 return {bind,ingest,draw,select,reset,controls,get visible(){return visible},get supported(){return size>0},get holding(){return holding},hold(t){holding=true;holdStart??=t},released(){holding=false}};
})();

