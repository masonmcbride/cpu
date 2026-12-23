'use strict';
const $=id=>document.getElementById(id);
const palette=['#51e2de','#ffba5c','#91e8a8','#c3a1ff','#fb8b97','#89bbff','#fff282','#79f5c4'];
const offline=location.protocol==='file:';
const base=$('base').getContext('2d'), fx=$('glow').getContext('2d');
for(const ctx of [base,fx]) ctx.scale(1.5,1.5);
const fmt=n=>n.toLocaleString('en-US'), clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const bytes=n=>{let j=0;while(n>=1024&&j<4){n/=1024;j++}return +n.toFixed(2)+' '+['B','KiB','MiB','GiB','TiB'][j]};
const hex=(m,r=0,c=0)=>(m.relative?'+0x':'0x')+(m.ptr+BigInt((r*m.ld+c)*m.size)).toString(16);
const range=(v,n)=>v+'…'+(v+n-1);
function set(id,t){const e=$(id);if(e.textContent!==String(t)) e.textContent=t}
function press(id,v){$(id).setAttribute('aria-pressed',String(v))}
function el(tag,cls,t){const n=document.createElement(tag);n.className=cls;if(t!=null)n.textContent=t;return n}
let historyList=[], live=[], pid=0, kernel='', kind='transformer', pos=-1, pinned=null, lastOp=-1;
let playing=false, following=true, rate=1, playT=0, lastTick=0, active=false, busy=false, mode='fit', paths=true;
let serial=-1,offset=0,warning='',message='',ended=false, drawn=null, showing=null, dirty=true;
let sections=[],cards=[], cur=null, connected=offline, nbytes=0, bad=false;
function reset(){
 sumView.reset();transformerView.reset();pageView.reset();
 rate=1;$('speed').value='1';
 historyList=[];live=[];pid=0;kernel='';lastOp=-1;pos=-1;pinned=null;following=true;playing=false;
 ended=false;warning='';dirty=true;drawn=null;showing=null;bad=false;cur=null;
 $('hover').hidden=true;
}
function parse(text){
 if(bad)return;
 try{
 for(const line of text.trimEnd().split('\n')){
    if(!line)continue;
    if(line.startsWith('J 0 ')){hardware.counters(JSON.parse(line.slice(4)));dirty=true;continue}
    if(line.startsWith('S 0 ')){sumView.load(JSON.parse(line.slice(4)));dirty=true;continue;}
    const parts=line.split(' '), [code,stamp,phase]=parts,t=+stamp;
    const prev=historyList.at(-1);
    if(!Number.isSafeInteger(t)||t<0||(prev&&(prev.endT??prev.t)>t))throw Error('Invalid timestamp');
    if((code==='C'||code==='I')&&transformerView.visible){
      hardware.ingest(parts);continue;
    }
    if((code==='G'||code==='P')&&transformerView.visible){
      pageView.ingest(parts);
      continue;
    }
    if(code==='D'&&transformerView.visible){
      transformerView.vector(parts);
      continue;
    }
    if(code==='V'){
      if(prev?.code!=='T'||prev.endT!=null||!Number.isFinite(+phase))throw Error('Invalid output sample');
      prev.probe=+phase;prev.endT=t;prev.cpu=parts.length>3?+parts[3]:-1;
      continue;
    }
    if(historyList.length>=350000)throw Error('Viewer limit of 350,000 events reached. Showing the recorded prefix.');
    const tiles=[];
    if(code==='B'){kernel=phase;pid=parts[3]}
    else if(code==='M'){
      const [rows,cols,ld,size]=parts.slice(4).map(Number);
      if(![rows,cols,ld,size].every(x=>Number.isSafeInteger(x)&&x>0)||ld<cols||!Number.isSafeInteger(ld*rows*size)||!/^0x[0-9a-f]+$/i.test(parts[3]))throw Error('Invalid matrix metadata');
      if(rows*ld*size>24*1024**3||live.reduce((n,m)=>n+m.len,0)+rows*cols*size>24*1024**3)throw Error("Allocation exceeds this 24 GiB model.");
      if(live.some(m=>m.name===phase)||live.length>=8)throw Error('Require unique names and at most eight active buffers.');
      const ptr=BigInt(parts[3]);
      live=[...live,{name:phase,ptr,relative:ptr===0n,rows,cols,ld,size,len:rows*cols*size,shade:palette.find(col=>!live.some(m=>m.shade===col)),low:Number(ptr%512n)}];
    }else if(code==='F'){
      live=live.filter(m=>m.name!==phase)
    }else if(code==='T'){
      for(let p=3;p<parts.length;p++){
        const [name,op,rr,cc,hh,ww]=parts[p].split(','),r=+rr,c=+cc,h=+hh,w=+ww;
        const m=live.find(m=>m.name===name);
        if(!m||!['R','W','RW'].includes(op)||![r,c,h,w].every(Number.isSafeInteger)||r<0||c<0||h<1||w<1||r+h>m.rows||c+w>m.cols) throw Error('Invalid region '+parts[p]);
        tiles.push({m,r,c,h,w,op})
      }
      if(phase!=='check')lastOp=historyList.length;
    }else if(code==='H'){pageView.hold(t)}
    else if(code==='E'){ended=true;pageView.released();live=[]}
    else throw Error('Unknown event type');
    const ev={t,code,phase,tiles,live};
    if(transformerView.visible)transformerView.record(ev,historyList.length);
    historyList.push(ev);
 }
 }catch(e){bad=true;warning=e.message;console.error(e)}
 dirty=true;
}
function jump(i){
 pos=clamp(i,-1,historyList.length-1);
 cur=historyList[pos]||null;dirty=true;
}
function finish(){
 if((pageView.holding||!active&&ended)&&transformerView.visible&&!transformerView.ready)transformerView.prepare();
 if(pageView.supported&&!active&&!ended&&!offline)pageView.released();
 if(following&&!active&&historyList.length){
   if(transformerView.ready&&offline)return transformerView.start();
   if(pageView.supported){
      following=false;jump(historyList.length-1);
      if(transformerView.ready){$('speed').value='guide';rate=0}
      return;
   }
   following=false;
   jump(lastOp<0?historyList.length-1:lastOp);
 }
}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function poll(){
 while(true){
  try{
    const res=await fetch('events?s='+serial+'&off='+offset,{cache:'no-store'});
    if(!res.ok)throw Error('Disconnected');
    const data=await res.text(),cut=data.indexOf('\n'),meta=JSON.parse(data.slice(0,cut));
    if(meta.id!==serial){reset();serial=meta.id;offset=0}
    if(meta.offset!==offset){reset();offset=0;continue}
    const change=meta.active!==active||meta.busy!==busy||message!==meta.message||!connected;
    connected=true;active=meta.active;busy=meta.busy;message=meta.message;
    if(data.length>cut+1)parse(data.slice(cut+1));
    offset=meta.end;
    if(following&&pos!==historyList.length-1)jump(historyList.length-1);
    if(!meta.more)finish();
    if(change)dirty=true;
    if(!meta.more)await delay(12);
  }catch(e){connected=false;dirty=true;await delay(800)}
 }
}
async function post(action,data={}){
 try{
 const r=await fetch(action,{method:'POST',headers:{'X-Hud':'1','Content-Type':'application/json'},body:JSON.stringify(data)});
 if(!r.ok)throw Error(r.status===409?'A capture is already in progress.':'Collector unavailable.');
 }catch(e){warning=e.message;dirty=true}
}
function controls(){
 const any=historyList.length>0, paused=any&&!playing&&!following;
 set('link',offline?'Recorded':!connected?'Offline':active?'Receiving':'Local CPU');
 $('link').classList.toggle('good',!offline&&connected);
 const state=!offline&&pageView.supported&&!active&&ended&&cur?.code==='E'?'Released':!connected?'Offline':!any?busy?'Build':'Idle':following&&active?'Live':playing?'Replay':!active&&ended&&pos===lastOp?'Held':'Paused';
 set('state',state);$('state').className='tag '+((state==='Live'||playing)?'on':paused?'hold':'');
 const title=cur&&({M:'allocate '+cur.phase,F:'release '+cur.phase,H:'Matrices still allocated',E:'finished',B:'start',T:cur.phase}[cur.code]);
 set('now',any?(kernel==='gemm'?'GEMM':kernel==='attention'?'Attention':kernel)+'  /  '+(title==='attention'?'QKᵀ → softmax → V':title):'Awaiting a kernel');
 $('play').disabled=!any;$('prev').disabled=pos<=0;$('next').disabled=pos>=historyList.length-1;
 $('play').classList.toggle('isPlaying',playing||following&&active);
 $('seek').max=Math.max(historyList.length-1,0);$('seek').value=Math.max(pos,0);$('seek').disabled=!any;
 set('clock',any?((cur?.t||0)/1e6).toFixed(5)+' s':'0.000 s');
 set('event',any?fmt(pos+1)+' / '+fmt(historyList.length):'No events');
 $('follow').disabled=!active;$('follow').classList.toggle('on',active&&following);
 $('clear').disabled=active||busy||!any;
 $('run').disabled=!connected||active&&!busy;
 $('run').classList.toggle('stop',busy);
 $('run').querySelector('span').textContent=busy?(pageView.holding?'Release':'Stop kernel'):'Run kernel';
 for(const k of ['n','b','width','pace','hold',...kernels])$(k).disabled=busy||active;
 if(sumView.visible){
    sumView.render();
    if(kind==='sum'&&!busy)$('run').querySelector('span').textContent='Run again';
 }
 if(transformerView.visible)transformerView.render();
 if(pageView.supported)pageView.controls();
 set('message',warning||(!connected?'Collector disconnected. Restart the viewer to reconnect.':message));
}
function region(m){
 return cur?.tiles.find(t=>t.m===m)
}
function pin(m){
 if(pageView.visible){pageView.select(m,0);return}
 lensR=lensC=0; pinned=pinned===m?null:m;
 drawn=null;dirty=true;
}
function makeCards(ms){
 showing=ms;
 $('matrices').replaceChildren();
 cards=ms.map(m=>{
    const card=el('button','mat'), mini=el('span','mini'),bar=el('i',''),text=el('span','mattext');
    card.style.setProperty('--tint',m.shade);
    const ratio=m.cols/m.rows;
    mini.style.width=Math.max(7,55*Math.min(1,ratio))+'px';
    mini.style.height=Math.max(7,55*Math.min(1,1/ratio))+'px';
    mini.append(bar);
    const wrap=el('span','thumb');wrap.style.cssText='display:grid;place-items:center;width:55px;flex:none;height:55px';wrap.append(mini);
    const heading=el('div',''),op=el('span','op'),box=el('small',''),address=el('small','');
    heading.append(el('b','',m.name));
    if(transformerView.visible)heading.append(el('span','role',transformerView.roles[m.name]));
    heading.append(op,el('span','grow'),el('em','',bytes(m.len)));
    text.append(heading,box,address);card.append(wrap,text);card.onclick=()=>pin(m);
    card.title='Isolate '+m.name+' · '+m.rows+' × '+m.cols+' · base '+hex(m)+' · stride '+(m.ld*m.size)+' B';
    $('matrices').append(card);
    return {m,bar,box,address,card,op}
 });
}
function renderRail(ms){
 if(showing!==ms)makeCards(ms);
 $('empty').hidden=ms.length>0;
 set('empty',!historyList.length?'Run a kernel or connect an instrumented process. Its buffers will appear here as it registers them.':cur?.code==='E'?'Capture complete. Scrub back to inspect the released buffers.':'No registered buffers at this instant.');
 set('count',ms.length||'');set('bytes',bytes(nbytes));
 for(const {m,bar,box,address,card,op} of cards){
   const t=region(m);bar.hidden=!t;card.setAttribute('aria-pressed',String(m===pinned));
   op.textContent=t?t.op:'';
   card.classList.toggle('touch',!!t);
   if(t){
     const {r,c,h,w}=t;
     if(transformerView.visible){
       card.querySelector('em').textContent='['+r+', '+c+']';
       card.title=m.name+' · '+bytes(m.len)+' · '+t.op+' '+h+' × '+w+' · '+hex(m,r,c);
     }
     bar.style.cssText='left:'+(r>=0?100*c/m.cols:0)+'%;top:'+100*r/m.rows+'%;width:'+100*w/m.cols+'%;height:'+100*h/m.rows+'%';
     box.textContent='['+r+':'+(r+h)+', '+c+':'+(c+w)+']';
     address.textContent=hex(m,r,c)+' · '+bytes(h*w*m.size);
   }else{
     if(transformerView.visible){
        card.querySelector('em').textContent=bytes(m.len);
        card.title=m.name+' · '+m.rows+' × '+m.cols+' · '+hex(m);
     }
     box.textContent=m.rows+' × '+m.cols+' · '+(8*m.size)+' bit';
     address.textContent=hex(m);
   }
 }
 const focus=pinned||cur?.tiles[0]?.m||ms[0],detail=$('detail');
 detail.replaceChildren();
 if(!focus||(transformerView.visible&&!pinned))return;
 const t=region(focus),intro=el('div','');
 const span=el('b','',focus.name);span.style.color=focus.shade;
 intro.append(span,'  ·  '+focus.rows+' × '+focus.cols+'  ·  '+focus.size+' B / element');
 const info=el('code','');
 info.textContent='Base '+hex(focus)+'  ·  '+bytes(focus.ld*focus.size)+' stride';
 if(t) info.append(el('div','',t.h+' rows × '+t.w+' cols  ·  '+bytes(t.w*focus.size)+' / row'));
 detail.append(intro,info);
 detail.append(el('div','sub',(offline?'':'PID '+pid+'  ·  ')+(pinned?'Hover a cell for its address. Select again to show all.':'Select a buffer to inspect individual elements.')));
}
const X=u=>u<2?31:1375,Y=u=>u%2?664:32;
function cell(u,col,row){
 return [X(u)+13.2+Math.floor(col/16)*94+(col%16)*5.38,Y(u)+61.4+Math.floor(row/24)*134+(row%24)*5.23]
}
function rect(ctx,x,y,w,h,color,r=0){
 ctx.fillStyle=color;
 if(r){ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill()}else ctx.fillRect(x,y,w,h);
}
function word(ctx,x,y,t,size,color='#e8f1f6',weight=500,max=640){
 ctx.font=weight+' '+size+'px -apple-system,BlinkMacSystemFont,Arial,sans-serif';
 ctx.fillStyle=color;ctx.textBaseline='middle';ctx.textAlign='center';ctx.fillText(t,x,y,max)
}
const MB=1048576;
function striped(n,u){return Math.floor(n/512)*128+clamp(n%512-128*u,0,128)}
function local(m,u,off){return striped(m.low+off,u)-striped(m.low,u)}
function gcd(a,b){while(b){let v=a%b;a=b;b=v}return a}
function projection(s,x,y){
 const m=s.m;
 const y0=Math.floor((y-s.first)*m.rows/s.h),y1=Math.ceil((y+1-s.first)*m.rows/s.h);
 const x0=Math.floor(x*m.cols/64),x1=Math.ceil((x+1)*m.cols/64);
 const width=(x1-x0)*m.size;
 if(width>=512)return 15;
 let lanes=0;
 for(let row=y0;row<Math.min(y1,y0+s.period);row++){
    const off=(m.low+(row*m.ld+x0)*m.size)%512;
    for(let j=Math.floor(off/128);j<=Math.floor((off+width-1)/128);j++)lanes|=1<<(j%4);
    if(lanes===15)break;
 }
 return lanes;
}
function projectedOffset(s,u,row){
 const {period,prefix}=s;
 return Math.floor(row/period)*prefix[u][period]+prefix[u][row%period];
}
function allocation(ms){
 nbytes=ms.reduce((a,m)=>a+m.len,0);
 let first=0,slots=[0,0,0,0];
 sections=ms.map((m,i)=>{
   const h=clamp(Math.round((96-first)*m.len/ms.slice(i).reduce((s,x)=>s+x.len,0)),1,96-first-ms.length+1+i);
   const period=512/gcd(m.ld*m.size,512);
   const sec={m,first,h,period,prefix:[],origin:slots.slice(),end:[],mask:new Uint8Array(h*64)};
   for(let y=first;y<first+h;y++)for(let x=0;x<64;x++){
      sec.mask[(y-first)*64+x]=projection(sec,x,y)
   }
   first+=h;
   for(let u=0;u<4;u++){
     const p=sec.prefix[u]=[0];
     for(let r=0;r<period;r++){
       const start=r*m.ld*m.size;
       p.push(p[r]+local(m,u,start+m.cols*m.size)-local(m,u,start))
     }
     slots[u]+=projectedOffset(sec,u,m.rows);
     sec.end.push(slots[u]);
   }
   return sec;
 });
}
function back(ms){
 drawn=ms;
 if(!ms.includes(pinned)){pinned=null;lensR=lensC=0}
 allocation(ms);
 base.clearRect(0,0,1800,1300);
 for(let u=0;u<4;u++){
   const x=X(u),y=Y(u);
   rect(base,x+7,y+54,380,542,'#09151c');
   let used=0;
   for(const s of sections)used+=s.end[u]-s.origin[u];
   rect(base,x+138,y+9,239,42,'#0a141a');
   word(base,x+272,y+30,used?bytes(used)+' / 6 GiB':'6 GiB',21,'#b4c7ce',500,218);
   for(let row=0;row<96;row++)for(let col=0;col<64;col++){
     const [px,py]=cell(u,col,row),idx=row*64+col;
     const sec=mode==='fit'?sections.find(s=>row>=s.first&&row<s.first+s.h):sections.find(s=>s.origin[u]<(idx+1)*MB&&s.end[u]>idx*MB);
     const occupied=sec&&(mode==='capacity'||(sec.mask[(row-sec.first)*64+col]&(1<<u)));
     const owned=sec&&sec.end[u]>sec.origin[u];
     const alpha=owned?(pinned&&pinned!==sec.m?'19':!occupied?'14':(row===sec.first&&mode==='fit'?'aa':'85')):'';
     rect(base,px,py,4.62,4.5,owned?sec.m.shade+alpha:'#20303a');
   }

 }
 rect(base,538,1153,724,122,'#112022',8);
 const tw=686/Math.max(ms.length,1);
 if(transformerView.visible&&ms.length)word(base,900,1183,'QKV   /   '+bytes(nbytes)+' registered   ·   '+ms.length+' buffers   ·   FP32',23,'#bceee6',600);
 else if(ms.length)ms.forEach((m,j)=>word(base,557+tw*(j+.5),1183,m.name+'  '+bytes(m.len),22,m.shade,600,tw-15));
 else word(base,900,1183,'No registered buffers',23,'#adc0c4');
 word(base,900,1221,mode==='fit'?'Matrix rows ↓    ·    Columns →    ·    Fit to allocation':'1 square = 1 MiB    ·    Untracked space is dark',19,'#c2cfd4');
 word(base,900,1254,'ILLUSTRATIVE PACKAGE LAYOUT AND ROUTING',16,'#9fbab7');
 $('plate').classList.add('ready')
}
// Fit mode projects the actual matrix rectangle. For each row, intersect
// its byte interval with this lane of the illustrative 4 x 128 byte striping.
function hits(t,s,u,trail){
 const {m,r,c,h,w}=t;
 let x0=64,x1=-1,y0=96,y1=-1;
 const stride=m.ld*m.size;
 if(mode==='fit'){
   let low=Infinity,high=-1,first=Infinity,last=-1;
   // The stripe pattern repeats in <= 512 rows. Cover its last repeat too.
   for(let rr=r;rr<r+Math.min(h,512);rr++){
       const start=m.low+rr*stride+c*m.size,end=start+w*m.size;
       const off=(start+512-u*128)%512;
       const a=start+(off<128?0:512-off);
       if(a>=end)continue;
       const z=end-Math.max(0,((end-1+512-u*128)%512)-127);
       low=Math.min(low,c+(a-start)/m.size);high=Math.max(high,c+(z-start)/m.size);
       first=Math.min(first,rr);last=Math.max(last,rr+512*Math.floor((r+h-1-rr)/512));
   }
   if(high<0)return null;
   x0=Math.floor(64*low/m.cols);x1=Math.ceil(64*high/m.cols)-1;
   y0=s.first+Math.floor(first*s.h/m.rows);y1=s.first+Math.ceil((last+1)*s.h/m.rows)-1;
 }else{
   let prev=-1,point=null;
   for(let rr=r;rr<r+h;rr++){
     const a=rr*stride+c*m.size,b=a+w*m.size;
     const packed=stride===w*m.size&&c===0;
     const head=s.origin[u]+projectedOffset(s,u,rr)-local(m,u,rr*stride);
     const st=head+local(m,u,a),end=head+local(m,u,packed?(r+h)*stride:b);
     if(st>=end){if(packed)break;continue}
     if(st>=6144*MB)break;
     const hi=Math.min(6143,Math.floor((end-1)/MB));
     for(let k=Math.max(prev+1,Math.floor(st/MB));k<=hi;k++){
         const [x,y]=cell(u,k%64,Math.floor(k/64));point=point||[x+2,y+2];
         rect(fx,x,y,4.9,4.9,m.shade);prev=k;
     }
     if(st>=6144*MB||packed)break;
   }
   return point;
 }
 for(let y=y0;y<=y1;y++){
   for(let x=x0;x<=x1;x++){
      if(!(s.mask[(y-s.first)*64+x]&(1<<u)))continue;
      const [px,py]=cell(u,x,y);
      rect(fx,px-.15,py-.15,4.95,4.95,m.shade);
   }
 }
 const [a,b]=cell(u,x0,y0),[v,z]=cell(u,x1,y1);
 if(!trail){
   fx.strokeStyle=m.shade;fx.lineWidth=1.6;fx.strokeRect(a-1,b-1,v-a+6.7,z-b+6.7);
 }
 return [(a+v+4.7)/2,(b+z+4.7)/2]
}
function path(points,color,width,dash=[],phase=0){
 fx.strokeStyle=color;fx.lineWidth=width;
 fx.setLineDash(dash);fx.lineDashOffset=phase;
 fx.beginPath();for(const [x,y] of points)fx.lineTo(x,y);fx.stroke();
 fx.setLineDash([])
}
function pulse(u,t,point,n,tick){
 const mirror=u>=2,low=u%2,m=t.m,color=m.shade;
 const x=mirror?1800-point[0]:point[0],y=point[1];
 const band=[-2.5,-1.5,1.5,2.5,-3.5,3.5,-.5,.5][n],lane=n*4;
 const ya=(low?960:340)+band*52+2.8,yb=(low?926:374)+band*34+1.825;
 const points=[[x,y],[Math.max(x,400),y],[423,ya],[434,ya],[534,yb],[563,yb],
 [570+lane,yb],[570+lane,low?715:580],[612+lane,low?682-lane:619+lane],
 [688+lane,low?682-lane:619+lane],[688+lane,544-lane],[760+lane,544-lane]];
 if(mirror)for(const p of points)p[0]=1800-p[0];
 const channel=mirror?1075-lane:725+lane;
 points.push([channel,544-lane],[channel,594],[channel,706],[668+lane,706],[668+lane,838],[703+lane,877]);
 if(sumView.visible&&cur.job){
   const cpu=cur.job[2],px=cpu>=8?1038:762;
   points.splice(-3,3,[px,706],[px,800],[px,cpu<4?1030:850]);
 }
 const flow=t.op==='W'?1:-1;
 fx.lineJoin='round';fx.lineCap='round';
 path(points,'#04141d99',5);
 path(points,color+'85',2.2);
 path(points,color,3.5,[20,68],flow*tick);
 if(t.op==='RW')path(points,color,2.5,[9,95],tick+42);
}
function mark(point,m){
 const [x,y]=point;
 const g=fx.createRadialGradient(x,y,1,x,y,22);
 g.addColorStop(0,m.shade+'93');g.addColorStop(1,m.shade+'00');
 rect(fx,x-22,y-22,44,44,g);
 for(const h of [-1,1])for(const v of [-1,1]){
   const lines=[[x+h*6,y+v*11],[x+h*11,y+v*11],[x+h*11,y+v*6]];
   path(lines,'#06111c',4);path(lines,m.shade,2.5);
 }
}
let lensR=0,lensC=0,lensRegion=null;
function lens(){
 lensRegion=null;
 const t=pinned&&region(pinned);
 $('lensControls').hidden=!t;
 if(!t)return;
 const {m,r,c,h,w}=t;
 lensR=clamp(lensR,0,Math.floor((h-1)/8)*8);
 lensC=clamp(lensC,0,Math.floor((w-1)/32)*32);
 const a=r+lensR,b=c+lensC;
 const hh=Math.min(h-lensR,8),ww=Math.min(w-lensC,32);
 lensRegion={m,a,b,hh,ww};
 const start=hex(m,a,b);
 rect(fx,650,188,500,272,'#08151dfc',6);
 fx.strokeStyle=m.shade;fx.lineWidth=2;fx.strokeRect(650,188,500,272);
 word(fx,900,219,m.name+'  ·  '+t.op+'    /    '+h+' × '+w+' tile',26,m.shade,620,465);
 word(fx,900,253,'Rows '+range(a,hh)+'     Cols '+range(b,ww),21);
 for(let i=0;i<8;i++)for(let j=0;j<32;j++){
    const u=Math.floor(((m.low+((a+i)*m.ld+b+j)*m.size)%512)/128);
    const x=677+j*14,y=278+i*15;
    rect(fx,x,y,12,13,i<hh&&j<ww?m.shade+['ff','ce','9f','76'][u]:'#1d2a32');
 }
 word(fx,900,425,'1 cell = '+m.size+' B    ·    '+start,20,'#c9dce4',500,466);
 set('rowN','Row +'+lensR+' · Col +'+lensC);
 for(const [id,disabled,name] of [['up',!lensR,'Previous rows'],['down',lensR+8>=h,'Next rows'],['left',!lensC,'Previous columns'],['right',lensC+32>=w,'Next columns']]){
   $(id).disabled=disabled;$(id).title=name;$(id).setAttribute('aria-label',name);
 }
}
for(const [id,row,col] of [['up',-8,0],['down',8,0],['left',0,-32],['right',0,32]]){
 $(id).onclick=()=>{lensR+=row;lensC+=col;dirty=true}
}
const emptyList=[];
function paint(tick){
 const ms=cur?.live||emptyList;
 if(!$('sumLines').hidden)return;
 if(pageView.visible){
    lensRegion=null;$('lensControls').hidden=true;
    nbytes=ms.reduce((n,m)=>n+m.len,0);
    pageView.draw(ms);return;
 }
 if(drawn!==ms)back(ms);
 fx.clearRect(0,0,1800,1300);
 if(!cur){lens();return;}
 const routes=[];
 const past=sumView.visible?pos:mode==='fit'?Math.max(0,pos-6):pos;
 for(let q=past;q<=pos;q++){
   const e=historyList[q];
   if(e.live!==ms||e.phase!==cur.phase)continue;
   fx.globalAlpha=q===pos?1:.36/(1+(pos-q)*.4);
   for(const t of sumView.visible?sumView.viewTiles():e.tiles){
     if(pinned&&t.m!==pinned)continue;
     const index=ms.indexOf(t.m);
     if(index<0)continue;
     for(let u=0;u<4;u++){
        const p=hits(t,sections[index],u,q!==pos);
        if(q===pos&&p)routes.push([u,t,p,index])
     }
   }
 }
 fx.globalAlpha=1;
 if(paths&&routes.length){
    for(const [u,t,p,i] of routes)pulse(u,t,p,i,tick);
    if(!sumView.visible){
    for(const [x,y,w,h] of [[650,467,500,94],[650,733,244,86],[650,826,244,173]]){
       fx.strokeStyle=(pinned?.shade||'#7de5ee')+'cc';fx.lineWidth=2;fx.strokeRect(x+1,y+1,w-2,h-2);
    }
    rect(fx,658,839,226,45,'#08141cf2',5);
    word(fx,692,863,'L1D',18,'#e1effa',600);
    const ts=cur.tiles.filter(t=>!pinned||t.m===pinned);
    ts.forEach((t,j)=>{const w=150/ts.length;rect(fx,721+j*w,848,w-3,27,t.m.shade,3);
      word(fx,721+(j+.5)*w-1,863,t.m.name,17,'#061014',700,w-6)});
 }
 }
 if(mode==='fit')for(let u=0;u<4;u++)for(const s of sections){
   if(s.h<6||s.end[u]===s.origin[u])continue;
   const [cx,cy]=cell(u,1,s.first+1);
   const w=clamp(22+s.m.name.length*18,43,211);
   const clash=routes.some(([a,b,[x,y]])=>a===u&&b.m===s.m&&y<cy+48&&x<cx+w+14);
   const top=clash&&s.h>=16?cell(u,1,s.first+s.h-8)[1]:cy;
   rect(fx,cx,top,w,33,'#061118f2',4);
   word(fx,cx+w/2,top+17,s.m.name,24,s.m.shade,640,w-10);
 }
 for(const [,t,p] of routes)mark(p,t.m);
 if(sumView.visible){lensRegion=null;$('lensControls').hidden=true;sumView.paint(tick)}
 else {lens();if(transformerView.visible&&!lensRegion)transformerView.paint()}
}
function pick(event){
 const bounds=$('glow').getBoundingClientRect();
 const x=(event.clientX-bounds.x)*1800/bounds.width,y=(event.clientY-bounds.y)*1300/bounds.height;
 if(lensRegion&&x>=677&&x<1125&&y>=278&&y<398){
   const {m,a,b,hh,ww}=lensRegion,dr=Math.floor((y-278)/15),dc=Math.floor((x-677)/14);
   if(dr>=hh||dc>=ww)return;
   const r=a+dr,c=b+dc,addr=hex(m,r,c),u=Math.floor(((m.low+(r*m.ld+c)*m.size)%512)/128);
   return {m,text:m.name+'['+r+', '+c+']   '+m.size+' bytes\n'+(m.relative?'Offset  ':'Virtual  ')+addr+'\nModeled DRAM '+u+'  ·  128 B stripes'};
 }
 const u=(x>900?2:0)+(y>650?1:0);
 const tx=x-X(u)-13,ty=y-Y(u)-61;
 if(tx<0||ty<0||tx>371||ty>528)return;
 const col=Math.floor(tx/94)*16+Math.min(15,Math.floor((tx%94)/5.38));
 const row=Math.floor(ty/134)*24+Math.min(23,Math.floor((ty%134)/5.23));
 if(row>=96||col>=64)return;
 const index=64*row+col;
 if(mode==='capacity'){
   const match=sections.filter(s=>s.end[u]>index*MB&&s.origin[u]<(index+1)*MB);
   return {m:match[0]?.m,text:'DRAM '+u+'  /  modeled MiB '+index+'\n'+(match.map(s=>s.m.name+'  '+bytes(Math.min(s.end[u],(index+1)*MB)-Math.max(s.origin[u],index*MB))).join('\n')||'Untracked')};
 }
 const s=sections.find(v=>row>=v.first&&row<v.first+v.h);
 if(!s)return;
 const m=s.m;
 const r=Math.floor((row-s.first)*m.rows/s.h),rEnd=Math.ceil((row-s.first+1)*m.rows/s.h);
 const c=Math.floor(col*m.cols/64),cEnd=Math.ceil((col+1)*m.cols/64);
 let addr='No stripe in this cell';
 for(let j=r;j<Math.min(rEnd,r+512);j++){
   const a=(j*m.ld+c)*m.size,offset=(m.low+a+512-u*128)%512;
   const delta=offset<128?0:512-offset;
   if(delta<(cEnd-c)*m.size){
      const k=c+Math.floor(delta/m.size);
      addr=m.name+'['+j+', '+k+']  '+hex(m,j,k);break;
   }
 }
 return {m,text:'DRAM '+u+'  /  '+m.name+'  ·  modeled\nRows '+range(r,rEnd-r)+'   Cols '+range(c,cEnd-c)+'\n'+addr};
}
$('glow').onpointermove=e=>{
 const p=pick(e),tip=$('hover');
 tip.hidden=!p;$('glow').style.cursor=p?.m?'pointer':'default';
 if(!p)return;
 tip.textContent=p.text;
 tip.style.left=clamp(e.clientX+14,4,innerWidth-tip.offsetWidth-8)+'px';
 tip.style.top=clamp(e.clientY+14,4,innerHeight-tip.offsetHeight-8)+'px';
};
$('glow').onpointerleave=()=>$('hover').hidden=true;
$('glow').onclick=e=>{const p=pick(e);if(sumView.visible){$('hover').hidden=true;if(cur?.job)sumView.focus(cur.job,0,true);return}if(p?.m)pin(p.m);else if(pinned)pin(pinned);$('hover').hidden=true};
function resize(){
 const b=$('art').getBoundingClientRect();
 $('plate').style.width=Math.floor(Math.min(b.width,b.height*18/13))+'px'
}
new ResizeObserver(resize).observe($('art'));
function stopAt(i){
 following=playing=false;
 jump(i)
}
function timeOf(ev){return rate===0?(ev.guided??ev.t):ev.t}
function play(){
 if(sumView.single){sumView.toggle();return}
 if(!historyList.length)return;
 if(playing||active&&following){stopAt(pos);return}
 if(pos>=historyList.length-1||(!active&&pos===lastOp))jump(0);
 following=false;playing=true;lastTick=performance.now();playT=timeOf(historyList[pos]);dirty=true;
}
$('seek').oninput=e=>sumView.single?sumView.focus(null,+e.target.value):stopAt(+e.target.value);
$('prev').onclick=()=>sumView.single?sumView.focus(null,Math.max(0,sumView.phase-1)):stopAt(Math.max(0,pos-1));
$('next').onclick=()=>sumView.single?sumView.focus(null,Math.min(sumView.lastPhase,sumView.phase+1)):stopAt(pos+1);
$('play').onclick=play;
$('follow').onclick=()=>{following=true;playing=false;jump(historyList.length-1)};
$('speed').onchange=e=>{
 rate=e.target.value==='guide'?0:+e.target.value;
 if(cur)playT=timeOf(cur);lastTick=performance.now();
};
$('clear').onclick=()=>post('clear');
$('routes').onclick=()=>{paths=!paths;press('routes',paths);dirty=true};
for(const id of ['fit','capacity'])$(id).onclick=()=>{
 mode=id;press('fit',id==='fit');press('capacity',id!=='fit');drawn=null;dirty=true;
};
const kernels=['transformer','sum','gemm','attention'];
function options(){
 const isGemm=kind==='gemm',qkv=kind==='transformer';
 for(const k of kernels)press(k,k===kind);
 document.querySelector('.settings').hidden=$('slow').hidden=kind==='sum';
 $('keep').hidden=$('widthLabel').hidden=!qkv;
 if(kind==='sum')$('pace').checked=false;
 set('dim',qkv?'Prompt':isGemm?'Matrix size':'Tokens · d = 128');
 const n=+$('n').value,d=+$('width').value;
 for(const option of $('b').options){
   const k=n/Number(option.value);
   const events=(d/128)*(k+1)*(3*k/2+4)+(k+1)*(4*d/512+1)+(n+4*d)/128+1;
   option.disabled=(isGemm&&k>64)||(qkv&&events>340000);
 }
 if($('b').selectedOptions[0]?.disabled)$('b').value=Array.from($('b').options).find(o=>!o.disabled).value;
 dirty=true;
}
for(const id of kernels)$(id).onclick=()=>{
 kind=id;$('pace').checked=id==='transformer';$('b').value=id==='attention'?'64':'128';options()
};
$('width').onchange=$('n').onchange=options;
$('run').onclick=async()=>{
 if(busy){
    if(pageView.holding){following=true;playing=false;jump(historyList.length-1)}
    await post(pageView.holding?'release':'stop');return;
 }
 $('run').disabled=true;
 await post('run',{kernel:kind,n:+$('n').value,b:+$('b').value,width:+$('width').value,hold:$('hold').checked,profile:kind==='transformer'||kind==='sum',pace:$('pace').checked});
};
$('help').onclick=()=>$('guide').showModal();$('close').onclick=()=>$('guide').close();
$('full').onclick=()=>{const big=document.body.classList.toggle('big');$('full').title=big?'Restore side panel (F)':'Expand diagram (F)';$('full').setAttribute('aria-label',$('full').title);resize()};
document.addEventListener('keydown',e=>{
 if($('batchView').open||$('scoreView').open||$('guide').open||e.metaKey||e.ctrlKey||e.altKey||['SELECT','INPUT'].includes(e.target.tagName))return;
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play()}
 if(e.key==='ArrowRight')$('next').click();
 if(e.key==='ArrowLeft')$('prev').click();
 if(e.key.toLowerCase()==='f')$('full').click();
 if(e.key==='Escape'){if(pinned)pin(pinned);else if(document.body.classList.contains('big'))$('full').click()}
});
async function recorded(i){
 const buttons=[$('rec0'),$('rec1')];
 buttons.forEach((b,j)=>{b.disabled=true;press(b.id,i===j)});
 reset();message='';set('origin','Loading trace…');
 try{
    if(!(i?window.sumSnapshot:window.qkvSnapshot))await new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src=i?'snapshot.js':'qkv-data.js';
      script.onload=resolve;
      script.onerror=()=>reject(Error('Missing '+script.src.split('/').pop()+'. Open the complete web folder.'));
      document.head.append(script);
    });
    if(i)sumView.load(window.sumSnapshot);
    else{
      const buf=Uint8Array.from(atob(window.qkvSnapshot.packed),x=>x.charCodeAt(0));
      const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
      parse(await new Response(stream).text());
      message=window.qkvSnapshot.message;
      finish();
      if(location.hash==='#decode')$('decode').click();
    }
 }catch(e){warning=e.message}
 set('origin','');buttons.forEach(b=>b.disabled=false);dirty=true;
}
function cycle(now){
 if(playing&&sumView.single)sumView.advance(now);
 else if(playing){
   playT+=Math.max(0,now-lastTick)*1000*(rate||1);lastTick=now;
   let i=pos;
   while(i+1<historyList.length&&timeOf(historyList[i+1])<=playT)i++;
   if((sumView.visible&&i>=historyList.length-1)||(transformerView.ready&&pos<lastOp&&i>=lastOp)){
      playing=false;following=false;jump(lastOp);
    }else if(i!==pos)jump(i);
   if(pos>=historyList.length-1){
      playing=false;following=active;dirty=true;
   }
 }
 if(dirty){
   paint(playing?(sumView.visible||transformerView.visible?now/3:playT/4000):active&&following?now/4:(cur?.t||0)/4000);
   if(!sumView.visible)renderRail(cur?.live||emptyList);
   controls();dirty=false;
 }else if(!pageView.visible&&paths&&(playing||active&&following)&&cur?.tiles.length){
   paint(playing?(sumView.visible||transformerView.visible?now/3:playT/4000):now/4)
 }
 requestAnimationFrame(cycle);
}
resize();options();sumView.bind();transformerView.bind();pageView.bind();
if(offline){
 $('launcher').hidden=$('follow').hidden=$('clear').hidden=$('own').hidden=true;
 $('offline').hidden=false;
 $('rec0').onclick=()=>recorded(0);$('rec1').onclick=()=>recorded(1);
 recorded(location.hash==='#sum'?1:0);
}else{
 poll();
 if(['#sum','#transformer'].includes(location.hash)){
    $(location.hash.slice(1)).click();
    $('run').click();
 }
}
requestAnimationFrame(cycle);
