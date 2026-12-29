'use strict';
const $=id=>document.getElementById(id);
const all=sel=>Array.from(document.querySelectorAll(sel));
const hide=(id,v=true)=>{$(id).hidden=!!v};
const txt=(id,s)=>{$(id).textContent=s};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const kinds={correct:'确认正确',miss:'未检出',wrong_box:'框错行',wrong_text:'数字读错',skip:'已替换'};
const sources={upload:'新上传',wildreceipt:'候选票'};
const arms={feedback:'反馈',random:'随机'};
const title=t=>t==='v0'?'V0 冷启动':t.split('-')[0].toUpperCase()+' '+arms[t.split('-')[1]]+'组';
const signed=n=>n>0?'+'+n:String(n);
const btn=(id,caption,primary=false,enabled=true)=>'<button data-do="'+id+'" class="'+(primary?'primary':'')+'" '+(enabled?'':'disabled')+'>'+caption+'</button>';
const link=(url,caption,cls='')=>'<a class="'+cls+'" href="'+esc(url)+'" target="_blank" rel="noreferrer">'+esc(caption)+'</a>';
const pill=(label,cls='')=>'<span class="pill '+cls+'">'+esc(label)+'</span>';
const money=v=>v.amount||(!v.lines.length?'未定位':'读数无效');
const grid=(headers,rows)=>'<div class="tableBox"><table><thead><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
const line=(cells,cls='')=>'<tr class="'+cls+'">'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const hint=s=>'<div class="placeholder">'+esc(s)+'</div>';
const action=(s,active)=>'<span class="step '+(s===active?'current':s<active?'done':'')+'"><b>'+(s<active?'✓':s)+'</b>'+['','核验新票','对照选样','复核标注','微调验证'][s]+'</span>';
let state=null, tab='intake', key=null, original=null, chosen='', busy=false, flag=0, edit=false, pollId, roundSelected;
let trialSrc=null, trialImg=null, renderKey=0;
const record=()=>state?.rows.find(x=>x.key===key);
const running=()=>state?.training.status==='running';
const locked=()=>state?.locked||running();
function notice(s='',warn=false){
 txt('notice',s);hide('notice',!s);$('notice').classList.toggle('warn',warn);
 if(s&&$('notice').getBoundingClientRect().bottom<0)$('notice').scrollIntoView({block:'center'});
}
async function api(path,body=undefined) {
 const options={cache:'no-store',headers:{}};
 if(path.startsWith('training/')&&typeof AbortSignal.timeout==='function')options.signal=AbortSignal.timeout(8000);
 if(body!==undefined) {
   options.method='POST';
   options.headers['X-Receipt-Copy']='1';
   options.headers['Content-Type']=body instanceof File?body.type:'application/json';
   options.body=body instanceof File?body:JSON.stringify(body);
 }
 let response;
 try{ response=await fetch('/api/'+path,options) }
 catch(e){throw new Error('本机服务未连接。请重新启动新版工作台后刷新。')}
 const result=await response.json().catch(()=>({}));
 if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'操作未完成，请刷新后重试。');
 return result;
}
async function perform(fn,msg=''){
 if(busy)return;
 busy=true;notice(msg);document.body.classList.add('working');
 try{await fn()}
 catch(e){notice(e.message,true)}
 finally{busy=false;document.body.classList.remove('working');hide('loader');}
}
function confirmStep(heading,desc,label){
 txt('confirmTitle',heading);txt('confirmText',desc);txt('ok',label);
 return new Promise(resolve=>{
  const d=$('confirm');d.returnValue='';
  d.onclose=()=>resolve(d.returnValue==='ok');
  $('cancel').onclick=()=>d.close('no');$('ok').onclick=()=>d.close('ok');d.showModal();
 });
}
function setTab(t,scroll=true){
 tab=t;
 for(const b of all('nav button')){
   const selected=b.dataset.tab===t;
   b.setAttribute('aria-selected',String(selected));hide(b.dataset.tab,!selected);
 }
 hide('inputActions',t!=='intake'||locked());
 const canTrace=state.history.length>0;
 hide('trainActions',t!=='train'&&!(t==='history'&&canTrace));
 hide('flowLink',!canTrace);hide('export',t!=='train');hide('refresh',t!=='train');
 const label=state.training.status==='done'?'本轮已完成':running()?'微调与验证中':
   state.training.status==='failed'?'训练中断':state.locked?'已确认名单':'收集中';
 txt('eyebrow',t==='history'?'独立试用 · 固定 6 张验证票':'第 '+state.round+' / '+state.rounds+' 轮 · '+label);
 txt('title',{intake:'核验实付金额',train:'选样与微调',history:'版本对照'}[t]);
 txt('lead',t==='intake'?(state.locked?'本轮名单已确定，仍可查看当时的预测和标注。':
   '使用 '+title(state.parents.feedback)+' 识别。先核对金额所在行，再看数字。'):
   t==='train'?'两组各选 15 张，在各自上一版的基础上继续训练。':'验证结果只用于本副本，原工作台的模型和部署保持不变。');
 if(scroll){notice();window.scrollTo({top:0,behavior:'instant'})}
}
function byId(k){return '<button class="link" data-view="'+k.key+'">'+esc(k.code)+'</button>'}
function taskCell(r){
 if(!r.task) return !r.kind||r.kind==='skip'?'—':!state.locked?'待选样':!r.arms.length?'未入选':pill('待同步','warn');
 const value=r.status==='ready'?'已标 '+r.approved.amount:r.status==='invalid'?'核对标注':'去标注';
 return link(r.link,value+' #'+r.task)+(r.reason?'<small class="warn">'+esc(r.reason)+'</small>':'');
}
function paintLists(){
 const v=state;
 txt('remain','已识别 '+(v.reserve_total-v.bank.length)+' / '+v.reserve_total+' 张 · 可用替补 '+v.spares+' 张');
 $('recent').innerHTML=!v.rows.length?hint('还没有识别记录。完成核验后，可在这里查看反馈与标注进度。'):
 grid(['票号','来源','模型读数','反馈','反馈金额','标注'],v.rows.map(r=>line([byId(r),sources[r.source],esc(money(r.feedback)),
    r.kind?pill(kinds[r.kind],r.kind==='correct'?'':r.kind==='skip'?'neutral':'warn'):'待核验',esc(r.corrected||'—'),taskCell(r)],r.key===key?'focused':'')));
 const needed=v.needed-v.complete;
 hide('pendingBadge',needed===0);txt('pendingBadge',needed);
 const selectedOnly=v.locked&&$('onlySelected').checked;
 const items=[...v.rows].filter(r=>!selectedOnly||r.arms.length).sort((a,b)=>
    Number(!!b.arms.length)-Number(!!a.arms.length)||Number(a.status==='ready')-Number(b.status==='ready'));
 hide('filterWrap',!v.locked);
 $('roster').innerHTML=items.length?grid(['票号','来源','上报结果',...(v.locked?['入选组别']:[]),'标注任务'],
  items.map(r=>line([byId(r),sources[r.source],r.kind?esc(kinds[r.kind]):'待核验',
    ...(v.locked?[r.arms.map(a=>pill(arms[a],a==='random'?'neutral':'')).join('')||'—']:[]),taskCell(r)]))):
    hint(v.locked?'没有符合筛选的票。':'请先在核验新票页识别本轮候选。');
}
function paintPositions(){
 const slots=new Map(state.rows.filter(r=>r.position).map(r=>[r.position,r]));
 $('positions').innerHTML=Array.from({length:state.reserve_total},(_,j)=>{
   const r=slots.get(j+1), label=String(j+1).padStart(2,'0');
   if(!r)return '<button type="button" disabled>'+label+'</button>';
   const status=r.kind==='correct'?'good':r.kind?'error':'';
   return '<button type="button" data-view="'+r.key+'" class="'+status+'" aria-current="'+(r.key===key)+'" title="'+esc(r.code+' · '+(kinds[r.kind]||'待核验'))+'">'+label+'</button>';
 }).join('');
}
function paintStats(){
 const v=state;
 txt('count',v.count+' / '+v.reserve_total);txt('errorCount',v.errors+' 张报错');
 for(const k of ['wrong_box','miss','wrong_text','correct'])txt(k,v.counts[k]||0);
 txt('roundTitle','第 '+v.round+' 轮候选');
 txt('phase',v.locked?'已选 '+v.needed+' 张':v.ready?'可选样':'核验中');
 $('bar').style.width=Math.min(100,v.count*100/v.reserve_total)+'%';
 const missing=v.reserve_total-v.count;
 txt('tip',v.locked?'两组共用 '+v.overlap+' 张，已标注 '+v.complete+' / '+v.needed+' 张。':
   missing>0?'还需核验 '+missing+' 张。点击编号切换，绿色表示正确，橙色表示报错。':
   '本轮已核验完，两组各取 '+v.budget+' 张，合计需复核 '+v.selection.length+' 张。');
 $('lineage').innerHTML='<div><strong>'+v.training_size+'</strong>已有训练票</div><span>+</span><div><strong>'+v.budget+'</strong>本轮新增</div><span>→</span><div><strong>'+(v.training_size+v.budget)+'</strong>每组训练票</div>';
 txt('startExplain',v.round===1?'两组从同一份 V0 开始。冷启动 24 张用于训练，6 张固定验证。':'沿用原 6 张验证票。两组分别继承自己上一轮的权重和累计训练集。');
 hide('reserve',!v.bank.length||!v.rows.length);
 hide('choose',!v.rows.length);
 txt('choose',v.ready?'查看两组方案':'继续核验 · 还剩 '+missing+' 张');
 $('export').href='/api/receipts/'+v.round;
}
function qualityFile(n,stage,label){
 return '<a download href="/api/quality/'+n+'/'+stage+'">'+label+'</a>';
}
function paintQuality(v){
 if(!$('qualityPanel'))return;
 const q=v.quality;
 const stages=[];
 if(v.before_saved)stages.push(qualityFile(v.round,'before','送标前记录 ↓'));
 else if(v.quality_saved)stages.push(qualityFile(v.round,'feedback','核验记录 ↓'));
 if(q)stages.push(qualityFile(v.round,v.sealed?'sealed':'review',v.sealed?'入训核对表 ↓':'复核明细 ↓'));
 const tally=(name,c,total)=>{
    const correct=c.correct||0;
    const rate=total?(100*correct/total).toFixed(1)+'%':'—';
    return line([name,total,correct,c.miss||0,c.wrong_box||0,c.wrong_text||0,rate]);
 };
 const rows=[tally('用户初判',v.counts,v.count)];
 if(q){
    rows.push(tally('原模型 · 人工复核',q.model,q.reviewed));
    rows.push(tally('送标建议 · 人工复核',q.suggestion,q.reviewed));
 }
 let html='<div class="flex"><h2>核验与纠错统计</h2><div class="buttons">'+stages.join('')+'</div></div>'+
      grid(['记录来源','已核对','正确','漏检','框错行','数字读错','正确占比'],rows);
 if(!q){
   html+='<p>'+(v.before_saved?'送标前记录已保存。入选票在 Label Studio 中提交后，点击同步查看纠错结果。':
       '每次核验自动保存。确认选样后，系统先保存全轮统计，再把两组入选的票发到 Label Studio。')+'</p>';
 }else{
   html+='<p>入选 '+q.selected+' 张，已复核 '+q.reviewed+' 张。与送标建议相比，人工调整了 '+q.changed_boxes+' 个框，改了 '+q.changed_amounts+' 个金额。两项可能重合。</p>';
   html+='<p>原模型和送标建议分别对照最终标注。送标建议可能已使用参考框或你填写的金额。仅统计已复核的入选票，不能用作测试成绩。</p>';
   const checked=v.rows.filter(r=>r.review).sort((a,b)=>Number(a.review.agrees)-Number(b.review.agrees));
   if(checked.length){
     html+='<details id="qualityCases"'+(q.disagreements?' open':'')+'><summary>逐票差异 · '+q.disagreements+' 张初判与复核不一致</summary>';
     html+=grid(['票号','模型 / 送标 / 最终金额','初判','原模型复核','送标建议复核','人工调整'],checked.map(r=>{
       const d=r.review,a=d.suggestion_review;
       const changed=[a.box_changed?'框':'',a.amount_changed?'金额':''].filter(Boolean).join('、')||'未改';
       return line([byId(r),[r.feedback.amount,d.suggestion.amount,r.approved.amount].map(x=>esc(x||'—')).join(' / '),
        kinds[r.kind],pill(kinds[d.model_review.kind],d.agrees?'neutral':'warn'),kinds[a.kind],changed]);
     }))+'</details>';
   }
 }
 $('qualityPanel').innerHTML=html;
}
function paintMonitor(commands=''){
 const v=state,s=v.training,host=$('trainMonitor');
 const ready=!!s.monitor&&typeof TrainingPanel!=='undefined';
 host.hidden=!ready;
 $('actionSummary').parentElement.hidden=ready;
 if(ready){
   TrainingPanel.render(host,v.round,s,v.history.find(h=>h.n===v.round),{
     train:v.training_size+v.budget,val:v.val,commands
   });
 }
 return ready;
}
function paintTraining(){
 const v=state,s=v.training;
 paintQuality(v);
 const stage=s.status==='done'?5:!v.locked?(v.ready?2:1):v.needed>v.complete?3:4;
 $('steps').innerHTML=[1,2,3,4].map(i=>action(i,stage)).join('<i class="sep"></i>');
 txt('reviewTitle',v.locked?'本轮复核任务':'候选名单');
 txt('reviewHelp',v.locked?'同一张票只标一次。点任务号核对框和金额，点击 Submit 后返回同步。':
     '核验 30 张后生成两组名单。确认名单前可点击票号修改反馈。');
 let text='',commands='';
 const summary='<div class="facts"><span>反馈组 <b>'+v.budget+' 张</b></span><span>随机组 <b>'+v.budget+' 张</b></span></div>';
 if(!v.locked){
  text='<h2>本轮核验</h2><strong class="big">'+v.count+' / '+v.reserve_total+'</strong><p>'+(mixText(v.counts)||'等待核验')+'</p>'+summary;
  if(!v.ready)text+='<p>还需核验 '+(v.reserve_total-v.count)+' 张。核验完成才能确认名单。</p>';
  else{
   text+='<p>反馈组拟选 '+mixText(v.allocation)+'。</p><p>两组重合 '+v.overlap+' 张，共需标注 '+v.selection.length+' 张。</p>';
   if(v.overlap===v.budget)text+='<p class="warn">本轮两组名单相同，无法比较本轮选样的贡献。</p>';
   if(v.errors===0)text+='<p class="warn">本轮无错票，反馈组按检测分数从低到高选择正确票。</p>';
   text+='<p>确认后分组固定，将在本机标注平台创建入选任务。</p>';
  }
  commands=btn('freeze','确认选样并发往标注',true,v.ready)+btn('intake',v.ready?'返回检查':'继续核验');
 }else if(s.status==='done'){
  text='<h2>第 '+v.round+' 轮已完成</h2>'+summary+'<p>两组各有 '+(v.training_size+v.budget)+' 张训练票。'+(v.round<v.rounds?'下一轮将分别继承本组权重。':'三轮对照已完成。')+'</p>';
  commands=btn('history','查看验证结果',true)+(v.round<v.rounds?btn('advance','进入下一轮'):'');
 }else if(running()){
  text='<h2>GPU 训练中</h2><p>'+esc(s.model?title(s.model)+' · ':'')+esc(s.label)+'</p>';
  if(s.epoch)text+='<div class="track"><span style="width:'+100*s.epoch/v.detector+'%"></span></div><p>检测器已完成 '+s.epoch+' / '+v.detector+' 轮。</p>';
  text+='<p>两组依次训练。进度自动刷新，关闭页面不会终止已启动的训练。</p>';
 }else{
  const done=v.needed===v.complete;
  text='<h2>标注进度</h2><strong class="big">'+v.complete+' / '+v.needed+'</strong><div class="track"><span style="width:'+v.complete*100/v.needed+'%"></span></div>'+summary+
   '<p>两组重合 '+v.overlap+' 张。只需完成名单中 '+v.needed+' 张的正式标注。</p>';
  if(s.status==='failed')text+='<p class="warn">'+esc(s.message)+'</p>';
  if(done)text+='<p>只用最终提交的框和金额入训。每组微调检测器 '+v.detector+' 轮、金额识别头 '+v.ocr+' 轮，再用固定的 6 张票验证。</p>';
  if(!v.sealed){
    commands=btn('sync','同步标注与重试推送',!done);
    if(v.project)commands+=link(v.project,'打开本轮标注项目','btn');
  }
  commands+=btn('train',s.status==='failed'?'从已完成步骤重试':'开始两组微调',done,done);
 }
 const panel=paintMonitor(commands);
 $('actionSummary').innerHTML=panel?'':text;
 $('controls').innerHTML=panel?'':commands;
}

function mixText(picked){
 return [['wrong_box','错行'],['miss','漏检'],['wrong_text','读错'],['correct','确认正确']]
   .filter(([k])=>picked[k]).map(([k,label])=>label+' '+picked[k]+' 张').join('、');
}
function trend(history){
 const rows=history.map(h=>{
   const group=a=>h.models['n'+h.n+'-'+a];
   const count=group('feedback').train;
   return line(['<button class="link" data-round="'+h.n+'">N'+h.n+'</button>',count,h.errors+' / '+h.window,
      h.overlap+' / 15', ...['feedback','random'].map(a=>group(a).joint+' / 6'),
      signed(group('feedback').joint-group('random').joint)+' 张'],h.n===roundSelected?'focused':'');
 });
 return '<h2>两组逐轮对照</h2><p class="muted">点轮次查看详情。两组的正确数都要求金额框和数字同时正确。</p>'+
   grid(['轮次','每组训练票','报错 / 已核验','两组重合','反馈组正确','随机组正确','反馈减随机'],rows);
}
let replayRequest=0,linkedRound=null;
async function loadTrainingReplay(){
 const n=roundSelected,request=++replayRequest;
 const h=state?.history.find(item=>item.n===n);
 hide('historyMonitor');hide('replayHint');
 if(!h||!$('trainingReplay').open||typeof TrainingPanel==='undefined')return;
 txt('replayHint','正在读取第 '+n+' 轮记录…');hide('replayHint',false);
 try{
   const s=n===state.round?state.training:(await api('training/'+n)).training;
   if(request!==replayRequest)return;
   if(!s.monitor)throw new Error('找不到这一轮的训练曲线。');
   hide('replayHint');
   TrainingPanel.render($('historyMonitor'),n,s,h,{replay:true});
   // 等曲线占据最终高度再定位，否则页面底部空间不足会被浏览器截断。
   if(linkedRound===n&&tab==='history'){
     linkedRound=null;
     $('trainingReplay').scrollIntoView({block:'start'});
   }
 }catch(e){
   if(request===replayRequest){txt('replayHint',e.message);hide('replayHint',false)}
 }
}
function paintHistory(){
 const extra=state.extra15||[];
 if($('extra15')){
  hide('extra15',!extra.length);
  if(extra.length)$('extra15').innerHTML='<div class="flex"><h2>扩展验证 · 固定 15 张</h2>'+pill('WildReceipt')+'</div>'+
   '<p class="muted">各轮共用同一批 15 张票，只用于对比。原 6 张仍用于选模和准入。</p>'+
   grid(['版本','训练票','mAP@0.5','金额正确','框和金额都对','联合正确率','漏检','定位不符','读数错误','参考框读对'],
    extra.map(m=>line([title(m.tag),m.train,m.map50.toFixed(4),m.exact+' / 15',m.joint+' / 15',(100*m.joint/15).toFixed(1)+'%',m.miss,m.location,m.read,m.crop_exact+' / 15'],m.tag.startsWith('n'+roundSelected+'-')?'focused':'')))+
   '<p class="muted">参考框读对表示直接裁剪公开标注的金额区域后，OCR 读对的张数。联合正确要求预测框与参考框的 IoU ≥ 0.5，且金额一致。</p>'+
   '<div class="buttons"><a class="btn" href="/api/extra15/summary" download>导出扩展验证</a><a class="btn" href="/api/extra15/detail" download>逐票明细</a><a class="btn" href="/api/extra15/list" download>15 张清单</a></div>';
 }
 const history=state.history;
 hide('historyRound',!history.length);
 if(!history.some(h=>h.n===roundSelected))roundSelected=history.at(-1)?.n;
 $('historyRound').replaceChildren(...history.map(h=>new Option('第 '+h.n+' 轮',h.n,false,h.n===roundSelected)));
 const h=history.find(x=>x.n===roundSelected);
 hide('trainingReplay',!h||typeof TrainingPanel==='undefined');
 if(h)txt('replayTitle','查看第 '+h.n+' 轮训练曲线与用时');
 loadTrainingReplay();
 const selected=$('model').value;
 $('model').replaceChildren(...state.tags.map(t=>new Option(title(t),t,t===selected,t===selected)));
 hide('review',!h);
 hide('trend',history.length<2);
 if(history.length>=2)$('trend').innerHTML=trend(history);
 if(!h){
   $('metrics').innerHTML=hint('当前只有 V0。第一轮完成后，这里会列出两组模型的正确数、漏检、位置和耗时。');
   return;
 }
 const lastTicket=$('learnedTicket').value;
 $('learnedTicket').replaceChildren(...h.review.map(r=>new Option(
   r.code+' · '+kinds[r.kind]+' · '+r.arms.map(a=>arms[a]).join('、')+'组入选',r.key,false,r.key===lastTicket)));
 $('recheckButton').disabled=running();
 if($('learnedTicket').value!==lastTicket)hide('compareResult');
 const rows=Object.values(h.models).sort((a,b)=>Number(!!a.dataset)-Number(!!b.dataset)||a.tag.localeCompare(b.tag));
 let html=grid(['版本','训练票','mAP@0.5','金额正确','框和金额都对','漏检','错框','框对字错','P50 / P95 (ms)','体积'],
   rows.map(m=>line([title(m.tag),m.train,m.map50.toFixed(4),m.exact+' / 6',m.joint+' / 6',m.miss,m.location,m.read,
     m.p50.toFixed(1)+' / '+m.p95.toFixed(1),(m.bytes/1e6).toFixed(2)+' MB'],m.dataset?'focused':'')));
 html+='<div class="resultLine">'+rows.filter(m=>m.dataset).map(m=>'<div><div class="flex"><b>'+title(m.tag)+'</b>'+
   (m.gate_failures.length?pill('仅试用','warn'):pill('验证通过'))+'</div><p>继承 '+title(m.parent)+'，本轮读对数变化 '+signed(m.delta.exact)+' 张。新读对 '+m.gained+' 张，原本读对现出错 '+m.lost+' 张。</p>'+
   '<p>这轮补入的票里，'+mixText(h.picked[m.tag.split('-')[1]])+'。</p>'+
   '<p>累计新增 '+(m.counts.wildreceipt||0)+' 张。'+(m.gate_failures.length?'验证时'+esc(m.gate_failures.join('、'))+'。':'本副本不自动发布模型。')+'</p></div>').join('')+'</div>';
 html+='<p>第 '+h.n+' 轮两组各补 15 张，其中重合 '+h.overlap+' 张。'+(h.overlap===15?'两组本轮新增完全相同，不能据此比较选样效果。':'')+
   'mAP 衡量定位能力，联合正确要求选对金额行且数字正确。整票耗时按每张预热 1 次后计时 3 次统计。6 张固定验证票不能代表真实准确率。</p>';
 html+='<div class="buttons"><a class="btn" href="/api/ledger/'+h.n+'" download>导出验证账本</a><a class="btn" href="/api/receipts/'+h.n+'" download>导出选票明细</a>'+qualityFile(h.n,'before','送标前记录 ↓')+qualityFile(h.n,'sealed','入训核对表 ↓')+'</div>';
 $('metrics').innerHTML=html;
}
async function recheck(){
 if(busy||running())return;
 const n=roundSelected,id=$('learnedTicket').value;
 await perform(async()=>{
   hide('compareResult');
   const result=await api('recheck/'+n+'/'+id,{});
   const img=new Image();
   img.src='/api/photo/'+n+'/'+id;
   await img.decode();
   if(n!==roundSelected||id!==$('learnedTicket').value)return;
   const cell=v=>esc(v.amount||(v.box?'读数无效':'未定位'))+' '+pill(v.kind==='correct'?'框和金额都对':kinds[v.kind],v.kind==='correct'?'':'warn');
   const boxes=[['人工标注',result.box]];
   const rows=Object.entries(result.pairs).map(([a,p])=>{
     const label=arms[a]+'组';
     boxes.push([label+'微调前',p.before.box],[label+'微调后',p.after.box]);
     return line([label,p.included?'是':'否',cell(p.before),cell(p.after)]);
   });
   $('comparison').innerHTML=grid(['组别','本组训练用过这张票','微调前','微调后'],rows);
   txt('reviewTruth',result.code+' · 复核金额 '+result.truth);
   const show=i=>{
     const [label,box]=boxes[i];
     draw($('postCanvas'),img,box);
     txt('shownBox',label+(box?'的金额框。点图可放大。':'未检出金额框。'));
     all('#boxSwitch button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
   };
   $('boxSwitch').replaceChildren(...boxes.map(([label],i)=>{
     const button=document.createElement('button');
     button.textContent=label;button.onclick=()=>show(i);return button;
   }));
   show(0);hide('compareResult',false);notice();
 },'正在用本轮两个版本读取原票…');
}
$('learnedTicket').onchange=()=>hide('compareResult');
$('recheckButton').onclick=recheck;
$('postCanvas').onclick=()=>magnify($('postCanvas'));
function draw(canvas,img,box){
 const max=canvas===$('zoomCanvas')?4096:2300;
 const scale=Math.min(1,max/Math.max(img.naturalWidth,img.naturalHeight));
 canvas.width=Math.round(img.naturalWidth*scale);
 canvas.height=Math.round(img.naturalHeight*scale);
 const ctx=canvas.getContext('2d');
 ctx.drawImage(img,0,0,canvas.width,canvas.height);
 if(box){
   const [x,y,r,b]=box.map(v=>v*scale);
   const w=Math.max(2,Math.max(canvas.width,canvas.height)/470);
   ctx.lineWidth=w;ctx.strokeStyle='#00806a';ctx.fillStyle='#00ac8b1f';
   ctx.fillRect(x,y,r-x,b-y);ctx.strokeRect(x,y,r-x,b-y);
 }
}
function repaint(){
 if(original&&record())draw($('canvas'),original,$('showBox').checked?record().feedback.lines[0]?.box:null);
}
function magnify(offline=false){
 const r=record();
 if(!offline&&(!original||!r))return;
 const box=!offline&&$('showBox').checked?r.feedback.lines[0]?.box:undefined;
 const canvas=$('zoomCanvas');
 if(offline){
  const src=offline===true?$('trialCanvas'):offline;
  canvas.width=src.width;canvas.height=src.height;
  canvas.getContext('2d').drawImage(src,0,0);
 }else draw(canvas,original,box);
 canvas.style.width=Math.max(canvas.width,Math.min(1020,innerWidth*1.6))+'px';
 $('large').showModal();
 const d=$('magnifier');
 d.scrollLeft=box?(box[0]+box[2])/2/r.width*canvas.offsetWidth-d.clientWidth/2:0;
 d.scrollTop=box?(box[1]+box[3])/2/r.height*canvas.offsetHeight-d.clientHeight/2:0;
}
function setVerdict(kind){
 chosen=kind;
 all('#verdict button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.kind===kind)));
 hide('correction',!kind||kind==='correct'||kind==='skip');
 $('submit').disabled=!kind;
 txt('submit',kind==='correct'?'保存正确并继续':kind==='skip'?'换用本轮替补票':kind?'保存报错并继续':'请选择核验结果');
}
function paintReceipt(){
 paintPositions();
 const r=record(),v=state;
 for(const id of ['photo','paperTools','feedbackPane'])hide(id,!r);
 hide('startInfo',!!r);hide('empty',!!r);hide('formats',!!r);
 if(!r){
  txt('paperTitle','小票原图');$('empty').hidden=locked();
  txt('note','每轮取 30 张候选，两组各选 15 张。只有复核入选票后才能开始训练。');
  return;
 }
 const p=r.feedback,has=p.lines.length>0;
 txt('paperTitle',sources[r.source]+' · '+r.code);
 txt('modelName',title(v.parents.feedback)+' · 实付金额');
 txt('timing',Math.round(p.latency_ms)+' ms');
 txt('amount',money(p));
 txt('predictionDetail',has?'检测分数 '+(p.lines[0].score*100).toFixed(1)+'% · 请核对绿色框所在行':'没找到金额框，请核对合计行。');
 txt('note',r.source==='upload'?'点图放大。上传的原图像素和识别结果仅在本机留存。':'WildReceipt 公开训练分区 · 点图放大。请按票面核对，留意小计、税额、收款和找零。');
 const done=locked()||r.kind&&!edit;
 hide('feedbackForm',done);hide('feedbackDone',!done);
 if(done){
   let body='<div class="flex"><h3>'+esc(kinds[r.kind]||'未核验')+'</h3>'+(r.corrected?pill(r.corrected):'')+'</div>';
   if(r.task)body+='<p>'+taskCell(r)+'</p>';
   if(!r.task&&r.arms.length)body+='<p class="warn">入选任务待同步。</p>';
   if(r.reference)body+='<p>公开合计参考 '+esc(r.reference)+'。正式标注以票面为准。</p>';
   if(r.approved)body+='<p>人工标注金额 '+esc(r.approved.amount)+'</p>';
   if(r.review){
      const d=r.review;
      body+='<p>原模型复核为'+kinds[d.model_review.kind]+'，框重叠度 '+d.model_review.iou.toFixed(2)+'。</p>';
      body+='<p>送标时的建议金额 '+esc(d.suggestion.amount||'—')+'，复核为'+kinds[d.suggestion_review.kind]+'。</p>';
   }
   if(v.round>1&&r.kind)body+='<p>同票随机组读数为 '+esc(money(r.random))+'。此结果未参与反馈组排序。</p>';
   if(!locked()&&r.kind!=='skip')body+='<div class="buttons">'+btn('edit','修改反馈')+btn('trainpage','查看进度')+'</div>';
   $('feedbackDone').innerHTML=body;
 }else{
   const options=has?[...(p.amount?['correct']:[]),'wrong_box','wrong_text']:['miss'];
   if(v.spares>0)options.push('skip');
   $('verdict').innerHTML=options.map(k=>'<button type="button" data-kind="'+k+'" class="'+(k==='skip'?'skip':'')+'">'+(k==='skip'?'无法判读，申请替补':kinds[k])+'</button>').join('');
   $('corrected').value=r.kind&&r.kind!=='correct'?r.corrected:'';
   setVerdict(options.includes(r.kind)?r.kind:'');
 }
 const available=v.rows.filter(x=>!x.kind&&x.key!==key).length;
 hide('next',locked()||(!available&&!(r.source==='wildreceipt'&&v.bank.length&&done)));
 txt('next',available?'核验下一张（待核验 '+available+' 张）':'识别剩余候选');
 if(renderKey!==r.key){
   original=null;renderKey=r.key;
   const img=new Image(),ticketKey=r.key;
   img.onload=()=>{if(renderKey===ticketKey){original=img;repaint()}};
   img.onerror=()=>{if(renderKey===ticketKey){renderKey=null;notice('未能读取该张图片。请检查本地保存的票面。',true)}};
   $('canvas').getContext('2d').clearRect(0,0,$('canvas').width,$('canvas').height);
   img.src='/api/photo/'+v.round+'/'+r.key;
 }
}
async function refresh(prefer){
 const id=++flag;
 let v;
 try{v=await api('state')}
 catch(e){
   if(id===flag&&running()){
     clearTimeout(pollId);
     pollId=setTimeout(poll,4000);
   }
   throw e;
 }
 if(id!==flag)return;
 const changed=state?.round!==v.round;
 state=v;
 if(changed){key=null;renderKey=null;original=null;edit=false;roundSelected=null}
 if(prefer)key=prefer;
 if(!record()&&v.rows.length)key=(v.rows.find(x=>!x.kind)||v.rows[0]).key;
 hide('qa',!v.sandbox);
 $('studio').href=v.project||v.studio+'/projects/';
 setTab(tab,false);
 paintStats();paintReceipt();paintLists();paintTraining();paintHistory();
 clearTimeout(pollId);
 if(running())pollId=setTimeout(poll,2000);
}
async function poll(){
 if(!running())return;
 if(busy){pollId=setTimeout(poll,1000);return}
 const request=flag,n=state.round;
 try{
   // 只读取当前轮的轻量进度，不重绘票据、勾选状态或用户正在阅读的曲线。
   const next=await api('training/'+n);
   if(request!==flag)return;
   if(next.current===n&&next.training.status==='running'&&next.training.monitor){
     state.training=next.training;
     paintMonitor();
     pollId=setTimeout(poll,2000);
     return;
   }
   await refresh();
   if(state.round!==n)return;
   if(state.training.status==='done'){
     if(tab!=='train'||$('trainMonitor').hidden)notice('两组微调与开发验证已完成。可在版本对照中查看结果。');
     else notice();
   }else if(state.training.status==='failed')notice(state.training.message,true);
 }catch(e){
   if(running()&&n===state.round){
     if(typeof TrainingPanel!=='undefined')TrainingPanel.offline($('trainMonitor'));
     clearTimeout(pollId);
     pollId=setTimeout(poll,4000);
   }
 }
}
async function studioCheck(){
 try{
   const result=await api('studio');
   $('studio').classList.toggle('ok',result.up);
   $('studio').querySelector('span').textContent=result.up?'标注平台':'标注平台离线';
 }catch{}
}
function viewRow(id){
 edit=false;
 key=id;
 setTab('intake');
 paintReceipt();paintLists();
}
function fileOk(f){
 if(!['image/png','image/jpeg'].includes(f.type)||!f.size||f.size>12*1024*1024)throw new Error('请选用不超过 12 MB 的 JPG 或 PNG。');
}
async function loadBatch(){
 const pending=[...state.bank],n=state.round;
 if(!pending.length||locked())return;
 hide('loader',false);
 let first;
 try{
   for(const [i,code] of pending.entries()){
     txt('loadingText','正在识别 '+code+' · '+(i+1)+' / '+pending.length);
     const result=await api('reserve/'+n+'/'+code,{});
     first??=result.key;
   }
 }finally{edit=false;await refresh(first);hide('loader')}
}
async function reserve(){
 await perform(loadBatch);
}
function nextRow(){
 const here=record()?.position||0;
 const pending=state.rows.filter(r=>!r.kind&&r.key!==key);
 return pending.find(r=>r.position>here)||pending[0];
}
async function saveFeedback(e){
 e.preventDefault();
 if(!chosen||!record()||busy||locked())return;
 const correction=$('correction').hidden?'':$('corrected').value.trim();
 if(correction&&!/^[0-9]{1,9}\.[0-9]{2}$/.test(correction)){
  notice('请保留两位小数，例如 3.90。',true);$('corrected').focus();return;
 }
 await perform(async()=>{
    const code=record().code,replace=chosen==='skip';
     if(replace&&!await confirmStep('确认更换 '+code+'？','仅在票面无法判读时替换。系统会按顺序取一张替补，保留原抽签位置，确认后无法撤销。','确认替换'))return;
     const result=await api('feedback',{number:state.round,key,kind:chosen,amount:correction});
     edit=false;
     await refresh(result.key);
     if(replace){await loadBatch();notice(code+' 已替换，请核验新票。');return}
     const next=nextRow();
     if(next){key=next.key;paintReceipt();paintLists()}
     else if(state.ready)setTab('train');
     notice(code+' 已保存。'+(state.ready?'请检查分组情况，确认后再去标注。':''));
  });
}

async function processAction(id){
 if(!state||busy)return;
 if(id==='edit'){edit=true;paintReceipt();notice();return}
 if(id==='history'){roundSelected=state.round;paintHistory();setTab('history');return}
 if(id==='intake'||id==='trainpage'){setTab(id==='trainpage'?'train':id);return}
 const v=state,n=v.round,body={number:n};
 if(id==='freeze'){
   let content='从 '+v.count+' 张候选中为每组选择 '+v.budget+' 张。两组重合 '+v.overlap+' 张，共需复核 '+v.selection.length+' 张。\n';
   content+='系统会先保存本轮统计与原始预测，再把入选票送到 Label Studio。确认后无法修改本轮反馈。';
   if(!await confirmStep('确认第 '+n+' 轮名单',content,'确认并创建任务'))return;
   body.token=v.token;
 }
 if(id==='train'&&!await confirmStep('开始两组微调','两组各训练 '+(v.training_size+v.budget)+' 张。6 张用于开发验证，另用固定 15 张做扩展对比。','开始微调'))return;
 if(id==='advance'&&!await confirmStep('进入第 '+(n+1)+' 轮','新票将由第 '+n+' 轮反馈版识别，随机版同时给出对照。即使未通过准入，也只在独立实验中继续试用。已完成的所有模型都会保留。','进入下一轮'))return;
 await perform(async()=>{
   const result=await api(id,body);
   if(id==='freeze')$('onlySelected').checked=true;
   if(id==='advance'){$('onlySelected').checked=false;setTab('intake')}
   await refresh();
   if(id==='train'&&!$('trainMonitor').hidden){
     notice();
     $('trainMonitor').scrollIntoView({block:'start'});
     return;
   }
   if(id==='advance')await loadBatch();
   notice(result.warning||({sync:'已同步 '+result.submitted+' / '+result.count+' 张正式标注。',train:'训练已启动。进度会自动刷新。',
     freeze:'名单已固定。请完成入选票的标注，再点击同步。',advance:'已进入第 '+(n+1)+' 轮，使用本组上轮模型。'})[id],!!result.warning);
 },'正在处理，请稍候…');
}
async function tryModel(f){
 if(!f||busy)return;
 await perform(async()=>{
   fileOk(f);
   const t=$('model').value;
   hide('trialResult');
   const result=await api('trial/'+t,f);
   const url=URL.createObjectURL(f);
   const img=new Image();
   try{
     img.src=url;await img.decode();
     const v=result.prediction;
     draw($('trialCanvas'),img,v.lines[0]?.box);
     $('trialDetails').innerHTML='<h3>'+esc(title(t))+'</h3><strong>'+esc(money(v))+'</strong><p>用时 '+Math.round(v.latency_ms)+' ms。图片仅供本次试用。</p>';
     hide('trialResult',false);hide('retry',false);
     trialSrc=f;trialImg=img;notice();
   }finally{URL.revokeObjectURL(url)}
 },'正在本机运行试用模型…');
}
$('reserve').onclick=$('browse').onclick=reserve;
$('choose').onclick=()=>{
 if(state.ready){setTab('train');return}
 const first=state.rows.find(r=>!r.kind);
 if(first)viewRow(first.key);else reserve();
};
$('manage').onclick=()=>setTab('train');
$('tryFile').onclick=()=>$('trialFile').click();
$('trialFile').onchange=e=>{const file=e.target.files[0];e.target.value='';tryModel(file)};
$('retry').onclick=()=>tryModel(trialSrc);
$('trainingReplay').ontoggle=loadTrainingReplay;
$('historyRound').onchange=e=>{roundSelected=Number(e.target.value);paintHistory()};
$('model').onchange=()=>{hide('trialResult');if(trialSrc)hide('retry',false)};
$('feedbackForm').onsubmit=saveFeedback;
$('next').onclick=()=>{
 const next=nextRow();
 if(next)viewRow(next.key);else reserve();
};
$('refresh').onclick=()=>perform(async()=>{await refresh();await studioCheck();notice('已更新本机记录。')});
$('onlySelected').onchange=paintLists;
$('showBox').onchange=repaint;
$('trialCanvas').onclick=()=>magnify(true);
$('zoom').onclick=$('canvas').onclick=()=>magnify();
$('canvas').onkeydown=e=>{if(e.key==='Enter')magnify()};
$('zoomCanvas').onclick=$('close').onclick=()=>$('large').close();
$('large').onclick=e=>{if(e.target===$('large'))$('large').close()};
document.addEventListener('click',e=>{
 const b=e.target.closest('button');
 if(!b||b.disabled||busy||!state)return;
 const d=b.dataset;
 if(d.tab)setTab(d.tab);
 if(d.round){roundSelected=Number(d.round);paintHistory();$('historyRound').scrollIntoView({block:'center'})}
 if(d.kind)setVerdict(d.kind);
 if(d.view)viewRow(d.view);
 if(d.do)processAction(d.do);
});
for(const type of ['dragover','drop'])document.addEventListener(type,e=>e.preventDefault());
window.addEventListener('focus',studioCheck);
// 训练链接可以在进入下一轮后重看。这里仅读取记录，不会触发微调或切换轮次。
function openTrainingLink(){
 const target=location.hash.slice(1);
 if(state&&['intake','train','history'].includes(target)){setTab(target,false);return true}
 const match=location.hash.match(/^#training-(\d+)$/);
 if(!match||!state)return false;
 const n=Number(match[1]);
 if(n===state.round&&running()){
   setTab('train',false);
   $('trainMonitor').scrollIntoView({block:'start'});
 }else if(state.history.some(h=>h.n===n)){
   linkedRound=roundSelected=n;
   setTab('history',false);
   paintHistory();
   $('trainingReplay').open=true;
 }else return false;
 return true;
}
window.addEventListener('hashchange',openTrainingLink);
async function start(){
  await refresh();
  if(!openTrainingLink()&&state.locked)setTab('train',false);
  await studioCheck();
}
start().catch(e=>notice(e.message,true));
