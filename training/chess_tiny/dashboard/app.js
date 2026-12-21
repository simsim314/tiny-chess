const $ = id => document.getElementById(id);
const number = value => Number.isFinite(value) ? Math.round(value).toLocaleString() : '—';
const percent = value => Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : '—';
const topText = top => Array.isArray(top) ? (top[0] === top[1] ? `${top[0]}` : `${top[0]}–${top[1]}`) : `${top}`;
const exactPercent = value => Number.isFinite(value) ? `${+(value * 100).toFixed(6)}%` : '—';
const compact = value => value >= 1e6 ? (value / 1e6).toFixed(1) + 'M' : value >= 1000 ? (value / 1000).toFixed(0) + 'k' : value.toFixed(0);
const set = (id, value) => { $(id).textContent = value; };
const svgNS = 'http://www.w3.org/2000/svg';
let latestPayload = null;
const rangeSelect = $('chart-window');
try {
  const saved = localStorage.getItem('chess-tiny-chart-window');
  if ([...rangeSelect.options].some(option => option.value === saved)) rangeSelect.value = saved;
} catch (_) { /* Keep the default when browser storage is unavailable. */ }
rangeSelect.addEventListener('change', () => {
  try { localStorage.setItem('chess-tiny-chart-window', rangeSelect.value); } catch (_) {}
  if (latestPayload) render(latestPayload);
});
$('ensemble-metric').addEventListener('change', () => {
  if (latestPayload) render(latestPayload);
});
function node(tag, attrs, text) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}
function chart(id, points, percentage = false, bounds = null, label = null, color = '#a4e58b', comparison = [], moreSeries = []) {
  const series = [{points:comparison,color:'#8bb9ee'},{points,color},...moreSeries].map(line=>({
    ...line,points:line.points.filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y))
  }));
  const allPoints = series.flatMap(line=>line.points);
  if (!allPoints.length) {
    const message = document.createElement('span'); message.className = 'empty';
    message.textContent = 'Waiting for metrics in this range'; $(id).replaceChildren(message); return;
  }
  const svg = node('svg', {viewBox:'0 0 560 220',role:'img','aria-label': label || (percentage ? 'Training move accuracy over processed positions' : 'Training loss over processed positions')});
  const left = 46, right = 548, top = 12, bottom = 190;
  const minX = bounds?.minX ?? Math.min(...allPoints.map(p => p.x));
  const maxX = bounds?.maxX ?? Math.max(...allPoints.map(p => p.x));
  let minY = Math.min(...allPoints.map(p => p.y)), maxY = Math.max(...allPoints.map(p => p.y));
  const padding = Math.max((maxY - minY) * .13, percentage ? .0005 : .002);
  minY = Math.max(0, minY - padding); maxY += padding;
  if (percentage) maxY = Math.min(1, maxY);
  const tickScale = percentage ? 100 : 1;
  const decimals = Math.min(5, Math.max(percentage || maxY - minY > 40 ? 0 : 1,
    Math.ceil(-Math.log10((maxY - minY) * tickScale / 4))));
  const x = value => left + (value - minX) / (maxX - minX || 1) * (right - left);
  const y = value => bottom - (value - minY) / (maxY - minY || 1) * (bottom - top);
  for (let i = 0; i <= 4; i++) {
    const py = top + (bottom - top) * i / 4, value = maxY - (maxY - minY) * i / 4;
    svg.append(node('line',{x1:left,x2:right,y1:py,y2:py,stroke:'#29352e','stroke-width':1}));
    svg.append(node('text',{x:left-10,y:py+4,'text-anchor':'end'},(value*tickScale).toFixed(decimals)+(percentage?'%':'')));
  }
  for (let i = 0; i <= 4; i++) {
    const value = minX + (maxX-minX)*i/4;
    svg.append(node('text',{x:left+(right-left)*i/4,y:bottom+23,'text-anchor':'middle'},compact(value)));
  }
  for(const line of series) {
    if(!line.points.length) continue;
    const path = line.points.map((p,i) => `${i?'L':'M'}${x(p.x).toFixed(2)},${y(p.y).toFixed(2)}`).join(' ');
    const style={d:path,fill:'none',stroke:line.color,'stroke-width':line.width??(line.dash?1.8:2.5),'stroke-linejoin':'round'};
    if(line.dash) style['stroke-dasharray']=line.dash;
    svg.append(node('path',style));
    const last=line.points[line.points.length-1];
    svg.append(node('circle',{cx:x(last.x),cy:y(last.y),r:line.dash?2.25:3.5,fill:line.color}));
  }
  $(id).replaceChildren(svg);
}
function renderStockfishAudit(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const seen=p.positions??0, target=p.target_positions??c.target_positions??1;
  const status={collecting:'Collecting',completed:'Collection complete',interrupted:'Collection paused',failed:'Collection failed',disk_limit:'Disk reserve reached'};
  const stale=p.status==='collecting'&&payload.heartbeat_age_seconds>30;
  set('status',stale?'No recent updates':status[p.status]||'Waiting for collector');
  $('status').classList.toggle('stale',stale||p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first positions');
  set('stage-title','Legal source choices on Stockfish self-play positions.');
  set('architecture',`${c.engine||'Stockfish'} · depth ${c.depth??2} · frozen source heads`);
  set('loss-label','Main head illegal source %');
  set('loss',seen?exactPercent(p.baseline_illegal/seen):'—');
  set('loss-detail',`${number(p.baseline_illegal)} illegal choices`);
  set('accuracy-label','Parallel head illegal source %');
  set('accuracy',seen?exactPercent(p.baseline_side_illegal/seen):'—');
  set('accuracy-detail',`${number(p.baseline_side_illegal)} illegal choices`);
  set('positions-label','Unique positions collected');
  set('positions',number(seen));
  set('unique',`${number(p.checked)} positions checked`);
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  set('device',`${number(c.workers)} Stockfish workers`);
  set('epoch',target?'Collection progress':'Continuous collection');
  set('epoch-count',target?`${number(seen)} / ${number(target)} positions`:`${number(seen)} positions`);
  $('epoch-progress').style.width=target?Math.min(100,seen/target*100)+'%':'0%';
  set('checkpoint','Positions saved as games finish');
  set('eta',`${number(p.games)} games processed`);
  $('chart-range-control').hidden=true;
  $('legality-audit').hidden=true;
  set('chart-window-summary','Cumulative source legality');
  set('loss-chart-title','Main head illegal source %');
  set('accuracy-chart-title','Parallel head illegal source %');
  set('loss-legend','Audit');
  set('accuracy-legend-text','Audit');
  set('loss-chart-note','The top source square has no legal move');
  set('accuracy-chart-note','The top source square has no legal move');
  const points=[...(payload.events||[]),p].filter(row=>row.positions>0);
  chart('loss-chart',points.map(e=>({x:e.positions,y:e.baseline_illegal/e.positions})),true,null,'Illegal source choices from the main head','#f3a192');
  chart('accuracy-chart',points.map(e=>({x:e.positions,y:e.baseline_side_illegal/e.positions})),true,null,'Illegal source choices from the parallel head','#f3a192');
  set('dataset','Stockfish self-play · unique full FENs · queen promotions');
  set('metric-scope','Frozen checkpoint audit');
}
function renderStockfishSide(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const joint=c.stage==='joint_legality';
  const stale=p.status==='training'&&payload.heartbeat_age_seconds>60;
  const status={training:'Training',completed:'Completed',interrupted:'Paused'};
  const seen=p.positions??0;
  const rate=key=>seen?exactPercent(p[key]/seen):'—';
  set('status',stale?'No recent updates':status[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',stale);
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first pass');
  set('stage-title',joint?'Joint source and move-list legality on Stockfish self-play':'Parallel source head on Stockfish self-play');
  set('architecture',joint?`Depth ${c.depth??2} · Main LR ${c.learning_rates.source_main??c.learning_rates.rest} · Helper LR ${c.learning_rates.source_side} · Rest LR ${c.learning_rates.rest}`:`Depth ${c.depth??2} · 32 → 256 → 1024 → 256 → 64 · LR ${c.learning_rate??'—'}`);
  const firstLabel=joint?'Main head illegal source %':'Frozen helper illegal source %';
  const firstMetric=joint?'main_illegal':'baseline_side_illegal';
  set('loss-label',firstLabel);
  set('loss',rate(firstMetric));
  set('loss-detail',`${number(p[firstMetric])} illegal choices`);
  set('accuracy-label','Parallel helper illegal source %');
  set('accuracy',rate('parallel_illegal'));
  set('accuracy-detail',`${number(p.parallel_illegal)} illegal choices`);
  set('positions-label','Positions processed');
  set('positions',number(p.positions_trained));
  set('unique',joint?`${number(p.labelled_window)} positions with full move lists`:`${number(seen)} compared · ${number(p.positions_collected)} collected`);
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  set('device',p.device??'—');
  set('epoch',`Pass ${number(p.epoch)}`);
  set('epoch-count',`${joint?'Combined':'Legality'} loss ${Number.isFinite(p.train_loss)?p.train_loss.toPrecision(4):'—'}`);
  $('epoch-progress').style.width='0%';
  set('checkpoint',p.checkpoint_pass?`Saved at pass ${number(p.checkpoint_pass)}`:'Waiting for checkpoint');
  const freshRate=p.fresh_positions?exactPercent(p.fresh_parallel_illegal/p.fresh_positions):'—';
  set('eta',joint?`${exactPercent(p.decoder_exact_rate)} exact legal move lists · ${number(p.new_labelled_positions)} new positions this pass`:`${freshRate} illegal before training on ${number(p.fresh_positions)} new positions`);
  $('chart-range-control').hidden=true;
  renderStockfishValidation(payload);
  set('chart-window-summary','Source legality by positions processed');
  set('loss-chart-title',firstLabel);
  set('accuracy-chart-title','Parallel helper illegal source %');
  set('loss-legend',joint?'Training':'Frozen');
  set('accuracy-legend-text',joint?'Training':'Tuned');
  set('loss-chart-note',joint?'Top source square has no legal move':'Original checkpoint on the same positions');
  set('accuracy-chart-note','Top source square has no legal move');
  const points=[...(payload.events||[]),p].filter(row=>row.positions>0&&(!joint||Number.isFinite(row.main_illegal)));
  chart('loss-chart',points.map(e=>({x:e.positions_trained,y:e[firstMetric]/e.positions})),true,null,firstLabel,'#f3a192');
  chart('accuracy-chart',points.map(e=>({x:e.positions_trained,y:e.parallel_illegal/e.positions})),true,null,'Parallel helper illegal source choices');
  set('dataset','Stockfish self-play · unique full FENs · queen promotions');
  set('metric-scope','Raw top square · legality only');
}
function renderStockfishValidation(payload) {
  const v=payload.validation||{};
  const joint=payload.config?.stage==='joint_legality';
  const firstMetric=joint?'main_illegal':'baseline_illegal';
  const ready=v.status==='ready';
  $('legality-audit').hidden=!v.status;
  if(!v.status) return;
  $('audit-examples').hidden=true;
  $('validation-chart').hidden=!ready;
  set('audit-title','Held-out Stockfish source legality');
  set('audit-note',joint?'The same reserved positions are evaluated every minute.':'The same reserved positions are evaluated at every checkpoint.');
  set('sample-count',ready?`${number(v.positions)} held out`:`Reserving ${number(v.positions)} / ${number(v.target)}`);
  set('audit-first-label',joint?'Main head illegal source %':'Original helper illegal source %');
  set('raw-legal',ready?exactPercent(v[firstMetric]/v.positions):'—');
  set('audit-first-detail',Number.isFinite(v[firstMetric])?`${number(v[firstMetric])} illegal choices`:'Waiting for evaluation');
  set('audit-second-label','Parallel helper illegal source %');
  set('selected-legal',ready?exactPercent(v.parallel_illegal/v.positions):'—');
  set('audit-second-detail',ready?`${number(v.parallel_illegal)} illegal choices · ${v.evaluated_live?new Date(v.updated_at).toLocaleTimeString():`Pass ${number(v.checkpoint_pass)}`}`:'Waiting for the fixed set');
  set('audit-third-label',joint?'Exact legal move lists':'Change in illegal rate');
  const change=ready?100*(v.parallel_illegal-v.baseline_illegal)/v.positions:0;
  set('selected-accuracy',joint?exactPercent(v.decoder_exact/v.positions):ready?`${change>0?'+':''}${change.toFixed(2)} pp`:'—');
  set('audit-third-detail',joint?`Precision ${exactPercent(v.decoder_precision)} · Recall ${exactPercent(v.decoder_recall)}`:ready?`${number(v.fixed)} corrected · ${number(v.regressed)} newly illegal`:'Tuned versus original');
  if (ready) {
    const metric=joint?'main_illegal':'parallel_illegal';
    const points=(payload.validation_history||[]).map(row=>({x:row.positions_trained,y:row[metric]/row.positions}));
    if (!joint) points.unshift({x:0,y:v.baseline_illegal/v.positions});
    chart('validation-chart',points,true,null,joint?'Held-out main head illegal source rate':'Held-out illegal source rate by training positions processed, with original checkpoint at zero');
  }
}
function renderReconstruction(payload) {
  const p=payload.progress||{}, c=payload.config||{}, v=p.validation||{}, t=p.reconstruction||{};
  const state={loading:'Loading positions',training:'Training',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  const stale=p.status==='training'&&payload.heartbeat_age_seconds>30;
  set('status',stale?'No recent updates':state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',stale||p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first batch');
  set('stage-title','Reconstructing chess positions from a learned 32D descriptor');
  set('architecture',`${c.encoder_blocks} encoder blocks of 32→8→32 · decoder ${c.decoder_widths.map(number).join('→')}`);
  set('loss-label','Reconstruction loss');
  set('loss',Number.isFinite(p.train_loss)?p.train_loss.toFixed(4):'—');
  set('loss-detail',t.losses?`Pieces ${t.losses.pieces.toFixed(3)} · Turn ${t.losses.turn.toFixed(3)} · Castling ${t.losses.castling.toFixed(3)} · EP ${t.losses.en_passant.toFixed(3)}`:'Pieces, turn, castling and en passant');
  set('accuracy-label','Exact position on holdout');
  set('accuracy',percent(v.position_exact));
  set('accuracy-detail','All 64 squares and all rule fields match');
  $('illegal-moves-card').hidden=false;
  set('legality-label','Exact board on holdout');
  set('illegal-moves',percent(v.board_exact));
  set('legality-detail',`Square accuracy ${percent(v.square_accuracy)} · Occupied squares ${percent(v.occupied_accuracy)}`);
  set('positions',number(p.positions_trained));
  set('unique',Number.isFinite(c.target_positions)?`${number(c.target_positions)} position target`:(p.active_file?`Training on ${p.active_file}`:'ChessBench position rows'));
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  set('device',`${c.device.toUpperCase()} · ${number(c.parameters)} parameters`);
  const completed=p.completed_shards??0;
  const target=Number.isFinite(c.target_positions);
  set('epoch',p.status==='completed'?(target?'Target reached':'Pass complete'):`Pass ${p.pass??1} · Shard ${number(Math.min(completed+1,c.total_shards))} / ${number(c.total_shards)}`);
  set('epoch-count',`Learning rate ${c.lr}`);
  const fraction=target?((p.positions_trained??c.target_start_positions)-c.target_start_positions)/(c.target_positions-c.target_start_positions):completed/c.total_shards;
  $('epoch-progress').style.width=Math.max(0,Math.min(100,100*fraction))+'%';
  set('checkpoint',`Checkpoints every ${c.checkpoint_seconds/60} min`+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',`Fixed validation every ${c.validation_seconds} sec`);
  $('illegal-moves-chart-card').hidden=false;
  $('recall-chart-card').hidden=false;
  $('audit-examples').hidden=true;
  $('legality-audit').hidden=!v.positions;
  set('audit-title','Rule fields on the fixed holdout');
  set('audit-note','En passant accuracy includes the no-target case.');
  set('sample-count',`${number(v.positions)} held out`);
  set('audit-first-label','Side to move');
  set('raw-legal',percent(v.turn_accuracy));
  set('audit-first-detail','Correct side');
  set('audit-second-label','Castling rights');
  set('selected-legal',percent(v.castling_accuracy));
  set('audit-second-detail',`All four flags correct · Individual flags ${percent(v.castling_bit_accuracy)}`);
  set('audit-third-label','En passant');
  set('selected-accuracy',percent(v.ep_accuracy));
  set('audit-third-detail',`Target present ${percent(v.ep_present_accuracy)} on ${number(v.ep_positions)} positions`);
  const series=[...(payload.events||[]),p].filter(row=>Number.isFinite(row.train_loss));
  const range=ChessChartRange.selectRange(series,rangeSelect.value,p.positions_trained);
  set('chart-window-summary',number(range.minX)+' – '+number(range.maxX)+' positions');
  set('loss-chart-title','Reconstruction loss');
  set('accuracy-chart-title','Exact decoded position');
  set('legality-chart-title','Exact decoded board');
  set('legality-legend-text','Training');
  set('recall-chart-title','Square accuracy');
  set('accuracy-chart-note','All squares and all rule fields match');
  set('legality-chart-note','All 64 squares match');
  set('recall-chart-note','Share of squares with the correct piece or empty class');
  chart('loss-chart',range.series.map(e=>({x:e.positions_trained,y:e.train_loss})),false,range,'Reconstruction loss');
  for(const [id,key,label] of [['accuracy-chart','position_exact','Exact decoded position'],['illegal-moves-chart','board_exact','Exact decoded board'],['recall-chart','square_accuracy','Square accuracy']]){
    chart(id,range.series.map(e=>({x:e.positions_trained,y:e.reconstruction?.[key]})),true,range,label);
  }
  set('dataset','ChessBench · played Lichess games');
  set('metric-scope','32D position reconstruction');
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function renderWeightComparison(payload, chartStart, range) {
  const p=payload.progress||{}, c=payload.config;
  const averaging=Boolean(c.weight_average_every);
  const heldout=Boolean(c.weight_average_holdout_positions);
  const key=averaging?'average':'ema', probeKey=averaging?'weight_average_probe':'ema_probe';
  const name=averaging?'Average':'EMA', probe=p[probeKey];
  const audit=$('legality-audit'), overview=$('ema-overview');
  if(audit.parentElement!==overview) overview.append(audit);
  audit.hidden=false;
  $('audit-examples').hidden=true;
  $('validation-chart').hidden=true;
  $('ema-probe-charts').hidden=!probe;
  set('audit-title',heldout?'Averaged weights on the fixed holdout':averaging?'Loss-weighted average versus live weights':'EMA versus live weights');
  const cadence=averaging
    ? `Snapshot every ${number(c.weight_average_every)} updates · ${number(c.weight_average_group_size)} snapshots per loss-weighted group · Test every ${number(c.weight_average_test_every)} updates · `
    : c.ema_probe_updates?`${number(c.ema_probe_sample)} random positions every ${c.ema_probe_updates} updates · `:'';
  const pull=c.weight_average_pull?`Live pull ${exactPercent(c.weight_average_pull)} per update · `:'';
  set('audit-note',`${cadence}${pull}${heldout?'Fixed positions and source-sampling seed · Average in green and starting checkpoint in blue':
    `Same positions and source-sampling seed · ${name} in green and live weights in blue`}`);
  const sampleDescription=heldout?'held-out positions':averaging?'recent training positions':probe?.latest?'draws in rolling window':'fixed training positions';
  set('sample-count',probe?`${number(probe.positions)} ${sampleDescription}${averaging?` · ${number(probe.groups)} groups · ${number(probe.snapshots)} snapshots`:''}`:'Preparing the comparison');
  const reference=heldout?'starting checkpoint':'live';
  set('weight-source-chart-title',`Main illegal source · ${name} and ${reference}`);
  set('weight-destination-chart-title',`Main illegal destination · ${name} and ${reference}`);
  const metrics=[
    ['first','raw-legal','Main illegal source','illegal_source',exactPercent],
    ['second','selected-legal','Main illegal destination','illegal_destination',exactPercent],
    heldout?['third','selected-accuracy','Total illegal choices','illegal_choices',number]:
      ['third','selected-accuracy','Combined legality loss','loss',value=>Number(value).toPrecision(4)],
  ];
  for(const [slot,id,label,metric,format] of metrics) {
    set(`audit-${slot}-label`,label);
    set(id,probe?`${name} ${format(probe[key][metric])}`:'—');
    const latest=probe?.latest;
    let detail='Waiting for comparison';
    if(probe&&heldout) {
      detail=`Starting checkpoint ${format(probe.baseline[metric])}`;
      if(metric==='illegal_choices'&&probe.best_saved) detail+=` · Best saved ${number(probe.best.illegal_choices)}`;
    } else if(probe) {
      detail=`Live ${format(probe.live[metric])}`+
        (latest?` · Latest draw ${name} ${format(latest[key][metric])}, live ${format(latest.live[metric])}`:'');
    }
    set(`audit-${slot}-detail`,detail);
  }
  if(probe) {
    const history=[...new Map([...(payload.events||[]),p].map(row=>row[probeKey]).filter(row=>row&&(!probe.latest||row.latest))
      .map(row=>[row.positions_trained,row])).values()];
    const probeRange=heldout?ChessChartRange.selectRange(
      history.map(row=>({...row,positions_trained:row.positions_trained-chartStart})),
      rangeSelect.value,(p.positions_trained??probe.positions_trained)-chartStart):range;
    for(const [id,metric,label] of [['ema-source-chart','illegal_source','Source'],['ema-destination-chart','illegal_destination','Destination']]) {
      const points=series=>history.map(row=>({x:row.positions_trained-chartStart,y:row[series][metric]}))
        .filter(row=>row.x>=probeRange.minX&&row.x<=probeRange.maxX);
      chart(id,points(key),true,probeRange,`${label} illegal percentage, ${name} and ${reference}`,'#a4e58b',
        points(heldout?'baseline':'live'));
    }
  }
}

function renderPermissivePolicy(payload) {
  const p=payload.progress||{}, c=payload.config;
  const deepOneHot=c.architecture==='permissive-policy64-32';
  const oneHot=deepOneHot||c.architecture==='permissive-policy64-16';
  const auxiliaryLogitInputs=oneHot&&c.auxiliary_logit_inputs;
  const sourceSide=oneHot&&c.source_side_blocks;
  const sourceOnly=sourceSide&&p.source_only_loss;
  const fixedSourceLR=sourceSide&&((p.positions_trained??c.schedule_start)-c.schedule_start)<(c.source_side_imitation_positions??0);
  const destinationEnsemble=oneHot&&c.destination_ensemble;
  const extended=c.architecture==='permissive-policy64-22';
  const replacement=extended&&Boolean(c.replacement_checkpoint);
  const jointReplacement=replacement&&c.joint_replacement;
  const boardSkip=c.replacement_board_skip?' · Board skips at every destination auxiliary layer':'';
  const sourceSkip=c.replacement_source_skip?' · Source-square skips at wide layers':'';
  const auxiliary=oneHot||extended||c.architecture==='permissive-policy64-aux8-11';
  const joint=oneHot||replacement||(auxiliary&&c.backbone_lr>0);
  const warming=extended&&!replacement&&(p.backbone_frozen??true);
  const auxiliaryWeight=c.auxiliary_weight??1;
  const legalityOnly=c.imitation_weight===0;
  const showAccuracy=oneHot?Boolean(c.weight_average_holdout_positions)||(p.imitation_weight??c.imitation_weight)>0:!auxiliary||(extended&&!legalityOnly);
  const lossTitle=sourceOnly?'Source training loss':'Combined loss';
  const accuracyTitle=sourceOnly?'Your source accuracy':'Your move accuracy';
  const state={loading:'Loading positions',training:'Training',testing_average:'Testing averaged weights',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  const stale=p.status==='training'&&payload.heartbeat_age_seconds>30;
  set('status',stale?'No recent updates':state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',stale||p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for first batch');
  set('stage-title',sourceSide?'Fine-tuning the king-capture policy with a private source branch':oneHot?`Training the ${c.residual_blocks}-block king-capture policy`:jointReplacement?'Fine-tuning the second-stage auxiliary policy':replacement?'Training the destination auxiliary head':extended?'Training the 22-block king-capture policy':joint?'Fine-tuning the king-capture policy and auxiliary heads':auxiliary?'Training legality heads on a frozen king-capture policy':'Training a policy for king-capture chess');
  set('architecture',oneHot
    ? `Main source · block ${c.source_blocks}${sourceSide||deepOneHot?` + ${c.source_side_blocks??c.private_source_blocks} private blocks`:''} · Main destination · block ${c.residual_blocks} · Auxiliary heads · ${auxiliaryLogitInputs?'each main head’s 64D input':`blocks ${c.auxiliary_source_block} and ${c.auxiliary_destination_block}`} · ${c.auxiliary_widths.join('→')}`
    : replacement
    ? `${jointReplacement?`22-block policy · Auxiliary source at block ${c.auxiliary_source_block}`:'Frozen 22-block policy'} · Auxiliary destination at block ${c.auxiliary_destination_block} · ${c.replacement_widths.join('→')}${boardSkip}${sourceSkip}`
    : extended
    ? `Main source at block ${c.extension_source_block} · Main destination at block ${c.extension_destination_block} · Auxiliary taps at blocks ${c.auxiliary_source_block} and ${c.auxiliary_destination_block}`
    : auxiliary
    ? `${joint?'':'Frozen '}${c.residual_blocks}-block policy · From at block ${c.auxiliary_source_block} · To at block ${c.auxiliary_destination_block} · 64→256→1024→64 per head`
    : c.destination_blocks
    ? `64 signed square values · ${c.source_blocks} source blocks + ${c.destination_blocks} destination blocks · 64→16→64`
    : '64 signed square values · 10 residual blocks of 64→16→64');
  const lossText=value=>Number.isFinite(value)?value.toFixed(4):'—';
  const illegalPercent=value=>Number.isFinite(value)?(value*100).toFixed(4)+'%':'—';
  set('loss-label',lossTitle);
  set('loss',lossText(p.train_loss));
  set('loss-detail',sourceOnly?(p.imitation_weight>0?'Source legality + weighted recorded-source loss':'Source legality'):c.source_ensemble?'Mean source and destination losses across eight branches, plus auxiliary losses':destinationEnsemble?'Mean destination loss across eight branches, plus source and auxiliary losses':jointReplacement?'Second-stage auxiliary source and destination legality':replacement?'Destination auxiliary legality':'Weighted training objective');
  set('accuracy-label',accuracyTitle);
  set('accuracy',percent(p.personal_move_accuracy));
  set('accuracy-detail',sourceOnly?'Top source matches your recorded source':'Exact recorded move on your sampled positions');
  $('accuracy-card').hidden=!showAccuracy;
  $('accuracy-chart-card').hidden=!showAccuracy;
  $('main-source-illegal-card').hidden=!joint;
  $('main-destination-illegal-card').hidden=!joint;
  $('main-source-illegal-chart-card').hidden=!joint;
  $('main-destination-illegal-chart-card').hidden=!joint;
  if(joint) {
    set('main-source-illegal',illegalPercent(p.main_raw_from_illegal_rate));
    set('main-destination-illegal',illegalPercent(p.main_raw_to_illegal_rate));
  }
  $('source-illegal-card').hidden=false;
  $('destination-illegal-card').hidden=false;
  $('source-illegal-chart-card').hidden=false;
  $('destination-illegal-chart-card').hidden=false;
  set('source-illegal',illegalPercent(p.raw_from_illegal_rate));
  set('destination-illegal',illegalPercent(p.raw_to_illegal_rate_given_valid_from));
  const fromTitle=replacement&&!jointReplacement?'Frozen auxiliary · Illegal source':auxiliary?'Auxiliary policy · Illegal source':'Illegal source %';
  const toTitle=auxiliary?'Auxiliary policy · Illegal destination':'Illegal destination %';
  set('source-illegal-label',fromTitle);
  set('source-illegal-title',fromTitle);
  $('destination-illegal-card').querySelector('.label').textContent=toTitle;
  $('destination-illegal-chart-card').querySelector('h2').textContent=toTitle;
  const auxiliarySourceTap=auxiliaryLogitInputs?'Final source descriptor':`Block ${c.auxiliary_source_block}`;
  const auxiliaryDestinationTap=auxiliaryLogitInputs?'Final destination descriptor':`Block ${c.auxiliary_destination_block}`;
  set('source-illegal-detail',auxiliary?`${auxiliarySourceTap} · Top source has no legal move`:'Top source has no legal move');
  set('destination-eligible',auxiliary?`${auxiliaryDestinationTap} · Top destination from a sampled legal source`:'Top destination from a sampled legal source');
  const chartStart=oneHot?(c.schedule_start??0):replacement?c.replacement_start:extended?c.extension_start:0;
  const latestPosition=(extended||oneHot)?Math.max(0,(p.positions_trained??chartStart)-chartStart):p.positions_trained;
  set('positions-label',oneHot&&chartStart?'Phase positions':replacement?'Auxiliary training positions':extended?'New policy positions':'Positions processed');
  set('positions',number(latestPosition));
  set('unique',(extended||oneHot&&chartStart)?`${number(p.positions_trained)} total training positions`:Number.isFinite(p.generated_positions)
    ? `${number(p.generated_positions)} generated · ${number(p.personal_positions)} yours`
    : `${number(p.personal_positions)} of your positions drawn`);
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  const onlyAuxiliary=replacement||(auxiliary&&!extended&&!oneHot);
  set('device',`${c.device.toUpperCase()} · ${number(onlyAuxiliary?c.trainable_parameters:c.parameters)} ${onlyAuxiliary?'trainable parameters':'parameters'}`);
  const positionBudget=oneHot?c.position_budget:c.replacement_positions;
  set('epoch',(oneHot||replacement)?`${number(latestPosition)} / ${number(positionBudget)} positions`:
    warming?`Backbone warm-up · ${number(p.extension_positions??0)} / ${number(c.warmup_positions)} positions`:`Epoch ${p.epoch??1} · ${number(p.global_step)} updates`);
  const activeAuxLR=p.effective_auxiliary_lr??c.lr;
  const decay=({linear:'Linear',log:'Logarithmic'})[c.replacement_lr_schedule]??'Cosine';
  const exploration=deepOneHot?` · Uniform legal source ${(100*(p.uniform_source_probability??c.uniform_source_initial)).toFixed(2)}%`:'';
  const lrDescription=c.weight_average_every?'Constant learning rate':fixedSourceLR?'Fixed through '+compact(c.source_side_imitation_positions):
    'Logarithmic decay to '+(sourceSide&&p.backbone_frozen?c.source_side_transition_lr:c.terminal_lr);
  set('epoch-count',oneHot
    ? `LR ${(p.effective_lr??c.lr).toExponential(3)} · ${sourceSide?(p.backbone_frozen?`Source branch only · through ${compact(c.source_side_warmup_positions)} positions`:'Whole network')+' · ':''}${lrDescription} · Auxiliary weight ${(sourceOnly?0:(p.auxiliary_weight??auxiliaryWeight)).toFixed(3)} · ${sourceOnly?'Recorded-source':'Recorded-move'} weight ${(p.imitation_weight??c.imitation_weight).toFixed(3)}${exploration}`
    : replacement
    ? `Destination auxiliary LR ${activeAuxLR===0?'0':activeAuxLR.toExponential(3)} · ${decay} decay to ${c.replacement_terminal_lr??0} · ${jointReplacement?`Backbone and source auxiliary LR ${c.backbone_lr}`:'Main policy frozen'}`
    : extended
    ? `New blocks LR ${c.extension_lr} · Auxiliary LR ${c.lr} · Original backbone ${warming?`frozen, then LR ${c.backbone_lr}`:`LR ${c.backbone_lr}`} · Imitation weight ${c.imitation_weight??0}`
    : (joint?`Main LR ${c.backbone_lr} · Auxiliary LR ${c.lr} · Auxiliary weight ${auxiliaryWeight}`:`Learning rate ${c.lr}`)+` · Imitation weight ${c.imitation_weight??1}`);
  $('epoch-progress').parentElement.hidden=!warming&&!replacement&&!oneHot;
  if(oneHot||replacement||warming) $('epoch-progress').style.width=Math.min(100,100*latestPosition/(positionBudget??c.warmup_positions))+'%';
  set('checkpoint',`Checkpoints every ${c.checkpoint_seconds/60} min`+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',p.active_file||'');
  $('legality-audit').hidden=true;
  set('dataset',c.generated_fraction?`${percent(1-c.generated_fraction-c.imitation_fraction)} ChessBench · ${percent(c.generated_fraction)} generated · ${percent(c.imitation_fraction)} yours`:'ChessBench · king-capture rollouts · simsim314 games');
  set('metric-scope','Training metrics');
  set('loss-chart-title',lossTitle);
  set('loss-chart-note',oneHot&&chartStart?'Phase positions':replacement?'Auxiliary training positions':extended?'New policy positions':'Cumulative positions processed');
  set('accuracy-chart-title',accuracyTitle);
  set('accuracy-chart-note',sourceOnly?'Top source matches your recorded source':'Exact recorded move on your sampled positions');
  const history=[...new Map([...(payload.events||[]),p].filter(row=>Number.isFinite(row.train_loss)).map(row=>[row.positions_trained,row])).values()];
  const series=chartStart?history.map(row=>({...row,positions_trained:row.positions_trained-chartStart})):history;
  const range=ChessChartRange.selectRange(series,rangeSelect.value,latestPosition,(extended||oneHot)?1_000_000:null);
  set('chart-window-summary',(extended||oneHot)&&latestPosition<=1_000_000?'Charts start after 1 million positions':
    number(range.minX)+' – '+number(range.maxX)+' positions');
  const charts=[
    ['loss-chart','train_loss',false,lossTitle],
    ['source-illegal-chart','raw_from_illegal_rate',true,fromTitle],
    ['destination-illegal-chart','raw_to_illegal_rate_given_valid_from',true,toTitle],
  ];
  if(joint) {
    const mainFromTitle=sourceSide||deepOneHot?'Source branch · Illegal source %':(extended||oneHot)?`Main policy · Illegal source % · block ${c.extension_source_block??c.source_blocks}`:'Main policy · Illegal source %';
    const mainToTitle=(extended||oneHot)?`Main policy · Illegal destination % · block ${c.extension_destination_block??c.residual_blocks}`:'Main policy · Illegal destination %';
    set('main-source-illegal-chart-title',mainFromTitle);
    set('main-destination-illegal-chart-title',mainToTitle);
    charts.push(['main-source-illegal-chart','main_raw_from_illegal_rate',true,mainFromTitle],
                ['main-destination-illegal-chart','main_raw_to_illegal_rate',true,mainToTitle]);
  }
  if(showAccuracy) charts.push(['accuracy-chart','personal_move_accuracy',true,accuracyTitle]);
  function objectiveValue(row) {
    if(sourceSide) return Boolean(row.source_only_loss)===Boolean(sourceOnly)?row.train_loss:null;
    if(replacement||oneHot) return row.train_loss;
    if(joint) {
      const sameImitation=!extended||(row.imitation_weight??0)===(c.imitation_weight??0);
      const samePrevious=!extended||(row.previous_policy_weight??0.1)===c.previous_policy_weight;
      return sameImitation&&samePrevious&&Number.isFinite(row.main_source_loss)&&
        (row.auxiliary_weight??1)===auxiliaryWeight?row.train_loss:null;
    }
    if(!legalityOnly) return row.train_loss;
    if(auxiliary) return (row.auxiliary_weight??1)===auxiliaryWeight?row.train_loss:null;
    return row.source_loss+row.to_loss;
  }
  for(const [id,key,isPercent,label] of charts) {
    chart(id,range.series.map(row=>({x:row.positions_trained,
      y:key==='train_loss'?objectiveValue(row):row[key]})),isPercent,range,label);
  }
  if(oneHot&&(c.ema_decay||c.weight_average_every)) renderWeightComparison(payload,chartStart,range);
  $('destination-ensemble-summary').hidden=!destinationEnsemble;
  $('ensemble-history').hidden=!destinationEnsemble;
  if(destinationEnsemble) renderPolicyBranches(p,c,range);
  $('error').hidden=!p.error;
  if(p.error)set('error',p.error);
}

function renderPolicyBranches(progress, config, range) {
  const labels=['Current','+10%','+20%','+30%','−10%','−20%','−30%','Hybrid'];
  const colors=['#a4e58b','#58c7d4','#8bb9ee','#ba9df0','#f2a472','#f5d36b','#e58cbc','#e2efeb'];
  const source=config.source_ensemble;
  const factors=config.destination_branch_lr_factors;
  const baseLR=progress.effective_lr??config.lr;
  const lossText=value=>Number.isFinite(value)?value.toPrecision(4):'—';
  set('ensemble-title',source?'Source and destination branches':'Destination branches');
  $('ensemble-source-rate').hidden=!source;
  $('ensemble-source-loss').hidden=!source;
  const rows=labels.map((label,i)=>{
    const row=document.createElement('tr'), name=document.createElement('td');
    const color=document.createElement('span'), title=document.createElement('span');
    color.className='branch-color';
    color.style.backgroundColor=colors[i];
    title.textContent=label;
    name.append(color,title);
    row.append(name);
    const values=[`${factors[i]}× · ${(baseLR*factors[i]).toExponential(3)}`];
    if(source) values.push(exactPercent(progress.source_branch_illegal_rates?.[i]),lossText(progress.source_branch_losses?.[i]));
    values.push(exactPercent(progress.destination_branch_illegal_rates?.[i]),lossText(progress.destination_branch_losses?.[i]));
    for(const value of values) {
      const cell=document.createElement('td');
      cell.textContent=value;
      row.append(cell);
    }
    return row;
  });
  $('destination-ensemble-rows').replaceChildren(...rows);
  const metric=$('ensemble-metric').value;
  const stages=source?['destination','source']:['destination'];
  const lines=stages.flatMap(stage=>colors.map((color,i)=>({color,dash:source&&stage==='destination'?'5 4':null,
    points:range.series.map(row=>({x:row.positions_trained,y:row[`${stage}_branch_${metric}`]?.[i]}))})));
  set('ensemble-chart-note',source?'Solid lines show source. Dashed lines show destination.':'Destination branches by training position');
  const percent=metric==='illegal_rates';
  chart('ensemble-chart',[],percent,range,percent?'Illegal choice percentages by branch':'Legality losses by branch',undefined,[],lines);
}

function renderValueDelta(payload) {
  const p=payload.progress||{}, c=payload.config;
  const scoreOnly=c.score_only;
  const restoring=scoreOnly&&p.status==='loading'&&p.positions_trained>0;
  const events=payload.events||[];
  const savedMetrics=restoring?events.findLast(row=>row.positions_trained<=p.positions_trained&&Number.isFinite(row.train_loss)):null;
  const metrics=savedMetrics||p;
  const metricNote=savedMetrics?' · Last saved training window':'';
  const scores=Boolean(c.score_loss_weight);
  const lossTitle=scoreOnly?'Score MSE':scores?'Combined score and delta loss':'Binned delta loss';
  const accuracyTitle=scoreOnly?'Score bin accuracy':'Delta bin accuracy';
  const errorTitle=scoreOnly?'Mean absolute score error':'Mean absolute delta error';
  const unit=scoreOnly?'positions':'pairs';
  const budget=scoreOnly?c.position_budget:c.pair_budget;
  const seriesStatus=payload.piece_count_series;
  const rangeLabel=c.piece_range?`${c.piece_range[1]}–${c.piece_range[0]} pieces`:null;
  const state={loading:restoring?'Rebuilding replay cache':scoreOnly?'Loading scored positions':'Loading scored moves',training:'Training',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  set('status',state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first batch');
  set('stage-title',scoreOnly?`Material cluster ${c.material_cluster} · ${c.material_rule}`:
    seriesStatus&&rangeLabel?`Model ${seriesStatus.stage} of ${seriesStatus.total} · ${rangeLabel}`:
    scores?'Learning position scores and move deltas':'Learning relative move values');
  const boardWeights=c.board_weights==='scalar'?'One learned board weight per block':'16→1 board gates';
  const pieceReadout=c.bins?`128→${c.bins} value bins · softmax-weighted score`:'128→1 with sigmoid';
  const encoder=c.encoder_blocks?`${c.shared_board?'Shared signed':'Signed'} 64D board encoder · ${c.encoder_blocks} residual blocks of 64→16→64 · ${boardWeights}`:
    c.piece_range?`128D board encoder · ${c.layer_norm?'LayerNorm · ':''}${pieceReadout}`:'Shared 128D board encoder · 128→128';
  const heads=c.value_heads?` · ${c.value_heads} heads with ${c.bins} value bins each`:c.bins&&!c.piece_range?` · ${c.bins} value bins`:'';
  set('architecture',scoreOnly?`128D board encoder · LayerNorm · ${pieceReadout}`:`${encoder}${heads} · ${c.delta_bins} delta bins`);
  set('loss-label',lossTitle);
  set('loss',Number.isFinite(metrics.train_loss)?metrics.train_loss.toFixed(5):'—');
  const headAverage=c.value_heads?` · averaged over ${c.value_heads} heads`:'';
  set('loss-detail',scoreOnly?`Squared error against the best available move’s win score${metricNote}`:scores?`Equal weights for score MSE and delta loss${headAverage}`:
    c.value_heads?`Binned delta loss averaged over ${c.value_heads} heads`:
    'Squared error weighted over neighboring delta bins');
  set('accuracy-label',accuracyTitle);
  set('accuracy',percent(scoreOnly?metrics.value_score_accuracy:p.value_delta_accuracy));
  set('accuracy-detail',scoreOnly?`Prediction and target round to the same value bin${metricNote}`:c.value_heads?'Final head and target round to the same delta bin':
    'Predicted and target deltas round to the same bin');
  $('illegal-moves-card').hidden=false;
  set('legality-label',errorTitle);
  const mae=scoreOnly?metrics.value_score_mae:p.value_delta_mae;
  set('illegal-moves',Number.isFinite(mae)?(100*mae).toFixed(2)+' pp':'—');
  const scoreError=!scoreOnly&&Number.isFinite(p.value_score_mae)?` · Score MAE ${(100*p.value_score_mae).toFixed(2)} pp`:'';
  set('legality-detail',`${c.value_heads?'Final head, in win-probability points':'Win-probability points'}${scoreError}${metricNote}`);
  set('positions-label',scoreOnly?'Training positions':'Training pairs');
  set('positions',number(p.positions_trained));
  set('unique',restoring?`${number(p.shards_loaded??0)} / ${number(c.data_sources)} shards restored`:
    scoreOnly?`${number(p.cached_positions??0)} positions cached for replay`:`${number(budget)} pair target`);
  // Speed over the last two minutes of logged progress: the scan alternates disk waits with fast
  // training bursts, so both a few-second rate and the since-start average mislead.
  const timed=events.filter(row=>row.updated_at&&Number.isFinite(row.positions_trained));
  const newest=p.updated_at?p:timed.at(-1);
  const oldest=newest&&timed.find(row=>Date.parse(newest.updated_at)-Date.parse(row.updated_at)<=120000);
  const span=oldest?(Date.parse(newest.updated_at)-Date.parse(oldest.updated_at))/1000:0;
  const speed=span>=20?(newest.positions_trained-oldest.positions_trained)/span:p.positions_per_second;
  set('speed',Number.isFinite(speed)?number(speed)+'/s':'—');
  set('device',`${c.device.toUpperCase()} · ${number(c.parameters)} parameters`);
  set('epoch',`${number(p.positions_trained??0)} / ${number(budget)} ${unit}`);
  const restoredLr=restoring?c.terminal_lr+(c.lr-c.terminal_lr)*.5*(1+Math.cos(Math.PI*Math.min(p.positions_trained/budget,1))):c.lr;
  const lr=(p.effective_lr??restoredLr).toExponential(3);
  const decay=c.terminal_lr&&c.terminal_lr!==c.lr?` · ${scoreOnly?'Cosine':'Logarithmic'} decay to ${c.terminal_lr.toExponential(0)}`:'';
  set('epoch-count',`${restoring?'Resume learning rate':'Learning rate'} ${lr}${decay}`);
  $('epoch-progress').style.width=Math.min(100,100*(p.positions_trained??0)/budget)+'%';
  set('checkpoint',`Checkpoints every ${c.checkpoint_seconds/60} min`+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',p.data_pass?`Data pass ${p.data_pass}${p.active_file?' · '+p.active_file:''}`:p.active_file||'');
  $('legality-audit').hidden=true;
  $('illegal-moves-chart-card').hidden=false;
  const series=[...events,p].filter(row=>Number.isFinite(row.train_loss));
  const range=ChessChartRange.selectRange(series,rangeSelect.value,p.positions_trained,1_000_000);
  set('chart-window-summary',p.positions_trained<=1_000_000?`Charts start after 1 million ${unit}`:
    number(range.minX)+' – '+number(range.maxX)+' '+unit);
  set('loss-chart-title',lossTitle);
  set('loss-chart-note',scoreOnly?'Cumulative training positions':'Cumulative before/after pairs');
  set('accuracy-chart-title',accuracyTitle);
  set('accuracy-chart-note',scoreOnly?'Nearest value bin matches':'Nearest delta bin matches');
  set('legality-chart-title',errorTitle);
  set('legality-legend-text','Training');
  set('legality-chart-note','Win-probability points');
  for(const [id,key,percentage,scale,label] of [['loss-chart','train_loss',false,1,lossTitle],
      ['accuracy-chart',scoreOnly?'value_score_accuracy':'value_delta_accuracy',true,1,accuracyTitle],
      ['illegal-moves-chart',scoreOnly?'value_score_mae':'value_delta_mae',false,100,errorTitle]]) {
    chart(id,range.series.map(row=>({x:row.positions_trained,y:scale*row[key]})),percentage,range,label);
  }
  set('dataset','ChessBench move scores · King-capture outcomes');
  const queue=payload.material_cluster_series;
  set('metric-scope',queue?`${queue.completed.length}/${queue.total} material clusters complete`:'Training metrics');
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function renderClusterSystem(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const pp=value=>Number.isFinite(value)?(100*value).toFixed(2)+' pp':'—';
  const state={loading:'Loading data',training:'Training',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  set('status',state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first batch');
  set('stage-title',`${c.clusters??30} material-cluster models trained as one system`);
  set('architecture','Each board routed to its own cluster model · learns 1 − V(after) − V(before) = p(move) − p(best) and both scores');
  set('loss-label','Training loss');
  set('loss',Number.isFinite(p.train_loss)?p.train_loss.toFixed(5):'—');
  set('loss-detail',`Delta + score loss · fresh data: now ${Number.isFinite(p.chunk_loss)?p.chunk_loss.toFixed(4):'—'}, start ${Number.isFinite(p.base_chunk_loss)?p.base_chunk_loss.toFixed(4):'—'}`);
  set('accuracy-label','Best move chosen · held out');
  set('accuracy',percent(p.holdout_best_move));
  set('accuracy-detail',`Starting system ${percent(p.base_holdout_best_move)} · fresh training data ${percent(p.chunk_best_move)} vs ${percent(p.base_chunk_best_move)}`);
  $('illegal-moves-card').hidden=false;
  set('legality-label','Regret · held out');
  set('illegal-moves',pp(p.holdout_regret));
  set('legality-detail',`Win probability lost vs the best move · starting system ${pp(p.base_holdout_regret)}`);
  set('positions-label','Training pairs');
  set('positions',number(p.positions_trained));
  set('unique',`${number(c.pair_budget)} pair target · ${percent(p.cross_cluster_pairs)} of pairs join two clusters`);
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  set('device',`${(c.device||'').toUpperCase()} · ${number(c.parameters)} parameters`);
  set('epoch',`${number(p.positions_trained??0)} / ${number(c.pair_budget)} pairs`);
  set('epoch-count',`Learning rate ${(p.effective_lr??c.lr??0).toExponential(2)} · cosine decay to ${(c.terminal_lr??0).toExponential(0)}`);
  $('epoch-progress').style.width=Math.min(100,100*(p.positions_trained??0)/(c.pair_budget||1))+'%';
  set('checkpoint','Checkpoints every 5 min'+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',p.active_file?`Data pass ${p.data_pass??1} · ${p.active_file}`:'');
  $('legality-audit').hidden=true;
  $('illegal-moves-chart-card').hidden=false;
  const series=[...(payload.events||[]),p].filter(row=>Number.isFinite(row.positions_trained));
  const range=ChessChartRange.selectRange(series,rangeSelect.value,p.positions_trained,null);
  set('chart-window-summary',number(range.minX)+' – '+number(range.maxX)+' pairs');
  const line=key=>range.series.filter(row=>Number.isFinite(row[key])).map(row=>({x:row.positions_trained,y:row[key]}));
  const scaled=key=>line(key).map(point=>({...point,y:100*point.y}));
  set('loss-chart-title','Loss');
  set('loss-legend','Green training window · blue starting system on fresh data · dashed now on fresh data');
  set('loss-chart-note','Fresh data = each new chunk scored before training on it');
  chart('loss-chart',line('train_loss'),false,range,'Training loss',undefined,line('base_chunk_loss'),
        [{points:line('chunk_loss'),color:'#e8e2c4',dash:'5 4'}]);
  set('accuracy-chart-title','Best move chosen');
  set('accuracy-legend-text','Green held out · blue starting system · dashed fresh training data');
  set('accuracy-chart-note','Share of positions where the top-valued move is a best move by p_win');
  chart('accuracy-chart',line('holdout_best_move'),true,range,'Best move chosen',undefined,line('base_holdout_best_move'),
        [{points:line('chunk_best_move'),color:'#a4e58b',dash:'5 4'},{points:line('base_chunk_best_move'),color:'#8bb9ee',dash:'5 4'}]);
  set('legality-chart-title','Regret');
  set('legality-legend-text','Green held out · blue starting system');
  set('legality-chart-note','Win-probability points lost by the chosen move, held-out positions');
  chart('illegal-moves-chart',scaled('holdout_regret'),false,range,'Regret',undefined,scaled('base_holdout_regret'));
  set('dataset',`ChessBench move scores · held out: ${(c.holdout_shards||[]).slice(0,2).join(', ')}`);
  set('metric-scope','Training, fresh-data and held-out metrics');
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function renderExpertSystem(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const pp=value=>Number.isFinite(value)?(100*value).toFixed(2)+' pp':'—';
  const fixed=(value,digits)=>Number.isFinite(value)?value.toFixed(digits):'—';
  const state={loading:'Loading data',training:'Training',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  set('status',state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first batch');
  const top=c.architecture==='move-value-residual-experts80x10-top3-bins32';
  const bins=top||c.architecture==='move-value-residual-experts32x12-bins32';
  const baseName=top?'old 32-expert net':c.reference_label||'30 material clusters';
  if(top){
    set('stage-title',`${c.experts??80} residual experts · top ${c.active??3} per board · ${c.layers??10} layers of ${c.width??32}D · ${c.bins??32} value bins · ${number(c.parameters)} weights`);
    set('architecture',`Mirrored board → one ${c.embedding??128}D sum → LayerNorm · gate ${c.embedding??128}→${c.experts??80} softmax, keep the top ${c.active??3} (rescaled to sum 1) · each chosen expert ${c.embedding??128}→${c.width??32} then ${c.layers??10} × (h + ReLU(Wh + b)) · [w₁h₁, w₂h₂, w₃h₃] → ${(c.active??3)*(c.width??32)}×${c.bins??32} layer → softmax bins · wake-up 1 in ${Math.round(1/(c.wake_rate||0.004))}: a random 4th expert at ${Math.round(100*(c.wake_share??0.25))}% of every slot · two-hot cross-entropy + ${c.pair_weight??1000} × difference error + ${c.balance_weight??0.01} × Switch load term`);
    set('loss-label','Bin cross-entropy');
    set('loss',fixed(p.bin_cross_entropy,4));
    set('loss-detail',`Total ${fixed(p.train_loss,4)} · difference MAE ${pp(p.pair_mae)} · score MAE ${pp(p.score_mae)}`);
  }else if(bins){
    set('stage-title',`${c.experts??32} residual experts · ${c.layers??12} layers of ${c.width??32}D · ${c.bins??32} value bins · ${number(c.parameters)} weights`);
    set('architecture',`Mirrored board → one ${c.embedding??128}D sum → LayerNorm · gate ${c.embedding??128}→${c.experts??32} softmax · each expert ${c.embedding??128}→${c.width??32} then ${c.layers??12} × (h + ReLU(Wh + b)) · weighted mix → plain ${c.width??32}×${c.bins??32} layer → softmax bins · two-hot cross-entropy + ${c.pair_weight??10} × difference error`);
    set('loss-label','Bin cross-entropy');
    set('loss',fixed(p.bin_cross_entropy,4));
    set('loss-detail',`Total ${fixed(p.train_loss,4)} · difference MAE ${pp(p.pair_mae)} · score MAE ${pp(p.score_mae)}`);
  }else{
    set('stage-title',`Gated ${c.experts??64}-expert value system · ${c.encodings??65} board encodings of ${c.width??256}D`);
    set('architecture','Gate 256→64 softmax weights 64 experts (LayerNorm 256→64→LayerNorm) · weighted 64D mix → small 64→1 head · learns V(other) − V(best) = p(best) − p(other)');
    set('loss-label','Training loss');
    set('loss',fixed(p.train_loss,5));
    set('loss-detail',`Difference MAE ${pp(p.pair_mae)} · score MAE ${pp(p.score_mae)} · held out ${fixed(p.holdout_loss,5)}`);
  }
  set('accuracy-label','Best move chosen · held out');
  set('accuracy',percent(p.holdout_best_move));
  set('accuracy-detail',`${baseName} ${percent(p.base_holdout_best_move)} · best ranked above the drawn move ${percent(p.pair_order_accuracy)} in training`);
  $('illegal-moves-card').hidden=false;
  set('legality-label','Regret · held out');
  set('illegal-moves',pp(p.holdout_regret));
  set('legality-detail',`Win probability lost vs the best move · ${baseName} ${pp(p.base_holdout_regret)}`);
  set('positions-label','Training positions');
  set('positions',number(p.positions_trained));
  const usage=p.expert_usage||[], alive=usage.filter(share=>share>0).length;
  const busiest=usage.length?Math.max(...usage):NaN;
  set('unique',`${number(c.position_budget)} target · best move + one other each · ${fixed(p.effective_experts,1)} experts in use, ${fixed(p.experts_per_board,1)} per board`
      +(top&&usage.length?` · ${alive}/${usage.length} experts chosen on held-out boards · busiest load ${percent(Math.max(...(p.expert_load||[NaN])))} of slots, least ${percent(Math.min(...(p.expert_load||[NaN])))}, largest mean weight ${percent(busiest)} (even ${percent(1/usage.length)})`:''));
  if(top){
    const until=c.bias_until, fade=c.bias_fade??0, at=p.positions_trained??0, load=p.expert_load||[];
    const weak=load.length?load.filter(share=>share<(c.weak_ratio??0.005)*Math.max(...load)).length:NaN;
    const phase=!until||at<until?`Balancing with the route bias${until?` until ${number(until)}`:''}`
      :fade&&at<until+fade?`Bias fading out, ${percent(1-(at-until)/fade)} left (gone at ${number(until+fade)})`:'Free routing: the gate decides';
    set('checkpoint',`${phase} · bias spread ${fixed(p.route_bias_spread??p.route_bias_max,3)} (a shift shared by all experts changes nothing) · weak experts (load < ${100*(c.weak_ratio??0.005)}% of the busiest) ${Number.isFinite(weak)?weak:'—'}: only they are woken, 1 board in ${Math.round(1/(c.wake_rate||0.004))}`
        +' · checkpoints every 5 min'+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  }
  const rate=p.recent_positions_per_second??p.positions_per_second;
  set('speed',Number.isFinite(rate)?number(rate)+'/s':'—');
  set('device',`${(c.device||'').toUpperCase()} · ${number(c.parameters)} parameters · last 2 min`);
  set('epoch',`${number(p.positions_trained??0)} / ${number(c.position_budget)} positions`);
  const left=Math.max(0,(c.position_budget??0)-(p.positions_trained??0)), hours=Number.isFinite(rate)&&rate>0?left/rate/3600:NaN;
  set('epoch-count',`Learning rate ${(p.effective_lr??c.lr??0).toExponential(2)} · cosine decay to ${(c.terminal_lr??0).toExponential(0)}${Number.isFinite(hours)&&p.status==='training'?` · about ${hours<1?Math.round(hours*60)+' min':fixed(hours,1)+' h'} left`:''}`);
  $('epoch-progress').style.width=Math.min(100,100*(p.positions_trained??0)/(c.position_budget||1))+'%';
  if(!top) set('checkpoint','Checkpoints every 5 min'+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',p.active_file?`Data pass ${p.data_pass??1} · ${p.active_file} chunk ${p.shard_chunk??''}`:'');
  $('legality-audit').hidden=true;
  $('illegal-moves-chart-card').hidden=false;
  const series=[...(payload.events||[]),p].filter(row=>Number.isFinite(row.positions_trained));
  const range=ChessChartRange.selectRange(series,rangeSelect.value,p.positions_trained,null);
  set('chart-window-summary',number(range.minX)+' – '+number(range.maxX)+' positions');
  const line=key=>range.series.filter(row=>Number.isFinite(row[key])).map(row=>({x:row.positions_trained,y:row[key]}));
  const flat=key=>Number.isFinite(p[key])&&range.series.length?[{x:range.minX,y:p[key]},{x:range.maxX,y:p[key]}]:[];
  const scaled=points=>points.map(point=>({...point,y:100*point.y}));
  set('loss-chart-title','Difference error');
  set('loss-legend',`Green training (fresh positions) · dashed held out · blue ${baseName}`);
  set('loss-chart-note','Mean |predicted − target| of p(best) − p(other), in pp; held out uses every move');
  chart('loss-chart',scaled(line('pair_mae')),false,range,'Difference MAE',undefined,scaled(flat('base_holdout_pair_mae')),
        [{points:scaled(line('holdout_pair_mae')),color:'#e8e2c4',dash:'5 4'}]);
  set('accuracy-chart-title','Best move chosen');
  set('accuracy-legend-text',`Green held out · blue ${baseName}`);
  set('accuracy-chart-note','Share of held-out positions where the top 1 − V(child) move is a best move by p_win');
  chart('accuracy-chart',line('holdout_best_move'),true,range,'Best move chosen',undefined,flat('base_holdout_best_move'));
  set('legality-chart-title','Regret');
  set('legality-legend-text',`Green held out · blue ${baseName}`);
  set('legality-chart-note','Win-probability points lost by the chosen move, held-out positions');
  chart('illegal-moves-chart',scaled(line('holdout_regret')),false,range,'Regret',undefined,scaled(flat('base_holdout_regret')));
  set('dataset',`ChessBench move scores · held out: ${(c.holdout_shards||[]).slice(0,2).join(', ')}`);
  set('metric-scope','Training and held-out metrics');
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function renderSideMoves(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const pp=value=>Number.isFinite(value)?(100*value).toFixed(2)+' pp':'—';
  const fixed=(value,digits)=>Number.isFinite(value)?value.toFixed(digits):'—';
  const state={loading:'Loading data',training:'Training',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  set('status',state[p.status]||'Waiting for training');
  $('status').classList.toggle('stale',p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the first batch');
  const joint=p.phase==='joint', at=p.positions_trained??0, frozen=c.frozen_positions??0, budget=c.position_budget||1;
  set('stage-title',`Move side net on the ${c.experts??80}-expert top-${c.active??3} network · ${number(c.side_parameters)} side weights · ${joint?'joint phase: both nets learn':'frozen phase: only the side net learns'}`);
  set('architecture',`One pass over the board, then every legal move: move code = from + to − captured rows (${c.move_width??32}D) · at each of the ${c.layers??10} blocks of the 3 chosen experts a 64→${c.taps??4} tap reads [expert stream ; move code] · 120 taps → 8 → 1 → Q = mover's win probability · BCE + ${c.pair_weight??1000} × difference to the best move · joint phase: half child pairs (as in pretraining), half all moves`);
  set('loss-label','Side net BCE');
  set('loss',fixed(p.side_bce,4));
  set('loss-detail',`Side loss ${fixed(p.side_loss,3)} · difference MAE ${pp(p.side_pair_mae)} · ${fixed(p.side_moves_per_position,1)} moves per position`+(c.rank_share?` · top-k hinge ${percent(p.side_rank_share)} of the loss (target ${percent(c.rank_share)})`:'')+(joint?` · expert net CE ${fixed(p.bin_cross_entropy,4)}, difference MAE ${pp(p.pair_mae)}`:''));
  set('accuracy-label','Best move chosen · held out');
  set('accuracy',percent(p.side_holdout_best_move));
  set('accuracy-detail',`Side net, one board pass · in its top 2 ${percent(p.side_holdout_top2)}, top 4 ${percent(p.side_holdout_top4)}, top 8 ${percent(p.side_holdout_top8)} · expert net on every child ${percent(p.holdout_best_move)}`);
  $('illegal-moves-card').hidden=false;
  set('legality-label','Regret · held out');
  set('illegal-moves',pp(p.side_holdout_regret));
  set('legality-detail',`Side net · expert net on every child ${pp(p.holdout_regret)} · side difference MAE ${pp(p.side_holdout_pair_mae)}`);
  set('positions-label','Training positions');
  set('positions',number(at));
  set('unique',`${number(budget)} target: ${number(frozen)} frozen + ${number(c.joint_positions)} joint · started from the pretrain at ${number(c.init_positions)}`);
  const rate=p.recent_positions_per_second??p.positions_per_second;
  set('speed',Number.isFinite(rate)?number(rate)+'/s':'—');
  set('device',`${(c.device||'').toUpperCase()} · ${number(c.parameters)} parameters · last 2 min`);
  set('epoch',`${number(at)} / ${number(budget)} positions`);
  const hours=Number.isFinite(rate)&&rate>0?Math.max(0,budget-at)/rate/3600:NaN;
  set('epoch-count',`Learning rate ${(p.effective_lr??0).toExponential(2)} · ${joint?`cosine from ${(c.joint_lr??0).toExponential(2)} to ${(c.terminal_lr??0).toExponential(0)}, both nets`:`constant ${(c.side_lr??0).toExponential(0)}, side net only`}${Number.isFinite(hours)&&p.status==='training'?` · about ${hours<1?Math.round(hours*60)+' min':fixed(hours,1)+' h'} left`:''}`);
  $('epoch-progress').style.width=Math.min(100,100*at/budget)+'%';
  set('checkpoint','Checkpoints every 5 min'+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  set('eta',p.active_file?`Data pass ${p.data_pass??1} · ${p.active_file} chunk ${p.shard_chunk??''}`:'');
  $('legality-audit').hidden=true;
  $('illegal-moves-chart-card').hidden=false;
  const series=[...(payload.events||[]),p].filter(row=>Number.isFinite(row.positions_trained));
  const range=ChessChartRange.selectRange(series,rangeSelect.value,at,null);
  set('chart-window-summary',number(range.minX)+' – '+number(range.maxX)+' positions');
  const line=key=>range.series.filter(row=>Number.isFinite(row[key])).map(row=>({x:row.positions_trained,y:row[key]}));
  const scaled=points=>points.map(point=>({...point,y:100*point.y}));
  set('loss-chart-title','Difference error');
  set('loss-legend','Green training · dashed held out');
  set('loss-chart-note','Mean |predicted − target| of p(best) − p(move), in pp');
  chart('loss-chart',scaled(line('side_pair_mae')),false,range,'Side difference MAE',undefined,[],
        [{points:scaled(line('side_holdout_pair_mae')),color:'#e8e2c4',dash:'5 4'}]);
  set('accuracy-chart-title','Best move in the side net\'s top k');
  set('accuracy-legend-text','Green top 1 · dashed top 2, 4, 8 · held out');
  set('accuracy-chart-note','Held-out positions where a best move by p_win is among the side net\'s top k');
  chart('accuracy-chart',line('side_holdout_best_move'),true,range,'Best move chosen',undefined,[],
        [{points:line('side_holdout_top2'),color:'#e8e2c4',dash:'5 4'},{points:line('side_holdout_top4'),color:'#8bb9ee',dash:'5 4'},
         {points:line('side_holdout_top8'),color:'#f3a192',dash:'5 4'}]);
  set('legality-chart-title','Regret');
  set('legality-legend-text','Green held out');
  set('legality-chart-note','Win-probability points lost by the chosen move, held-out positions');
  chart('illegal-moves-chart',scaled(line('side_holdout_regret')),false,range,'Regret');
  $('side-report-title').hidden=false;
  set('side-report-title','Side net · one board pass, then every legal move');
  $('trunk-report').hidden=false;
  set('trunk-report-note',joint?`Learning at the same rate as the side net · half of each batch is child pairs, as in pretraining`:`Frozen until ${number(frozen)} positions · these numbers stay at the pretrain's level until the joint phase`);
  set('trunk-loss',joint?fixed(p.bin_cross_entropy,4):'frozen');
  set('trunk-loss-detail',joint?`Two-hot cross entropy · difference MAE ${pp(p.pair_mae)}`:'No training in the frozen phase');
  set('trunk-best',percent(p.holdout_best_move));
  set('trunk-best-detail',`Scoring every child board · side net ${percent(p.side_holdout_best_move)}`);
  set('trunk-regret',pp(p.holdout_regret));
  set('trunk-regret-detail',`Difference MAE ${pp(p.holdout_pair_mae)} · side net ${pp(p.side_holdout_regret)}`);
  set('trunk-routing',Number.isFinite(p.effective_experts)?`${fixed(p.effective_experts,1)} of ${c.experts??80}`:'—');
  const usage=[...(p.expert_usage||[])].sort((a,b)=>b-a);
  set('trunk-routing-detail',`Effective experts: exp(entropy) of the mean gate weight`+(usage.length?` · busiest ${percent(usage[0])}, quietest ${percent(usage[usage.length-1])} · ${usage.filter(u=>u>0.005).length} above 0.5%`:'')+` · ${fixed(p.experts_per_board,2)} per board`+(c.free_balance?` · faint balancing push ${c.free_balance.toExponential(0)} per batch, bias spread ${fixed(p.route_bias_spread,2)}`:''));
  chart('trunk-loss-chart',scaled(line('pair_mae')),false,range,'Expert net difference MAE',undefined,scaled(line('holdout_pair_mae')));
  chart('trunk-accuracy-chart',[],true,range,'Expert net best move',undefined,line('holdout_best_move'));
  chart('trunk-regret-chart',[],false,range,'Expert net regret',undefined,scaled(line('holdout_regret')));
  const play=c.play;
  $('play-report').hidden=!play;
  if(play){
    const started=Number.isFinite(p.play_started_at);
    set('play-report-note',started?`Side net's moves → value net over its best ${topText(play.value_top)} → move · Stockfish ${play.movetime} ms labels the best ${topText(play.side_top)} for the side net (sizes drawn per game, kept the whole game) · ${play.games} games in parallel · up to ${percent(play.share)} of each half batch, about ${play.replay} draws per decision`:`Starts at ${number(play.from)} positions`);
    set('play-elo',number(p.play_elo));
    set('play-elo-detail',`${number(p.play_games)} games`+(Number.isFinite(p.best_elo)?` · best ${number(p.best_elo)}, weights saved in ${(play.folder&&play.folder!=='play')?play.folder+'/':''}${c.records_folder||'best-elo'}/`:'')+` · running K=16 rating ${number(p.play_elo_running)} · last ${number(p.play_recent_games)}: score ${percent(p.play_score)} · win ${percent(p.play_win_rate)} · draw ${percent(p.play_draw_rate)} · loss ${percent(p.play_loss_rate)} · ${fixed(p.play_plies,0)} plies`);
    set('play-regret',pp(p.play_regret));
    set('play-regret-detail',`Side net's top move ${pp(p.play_side_regret)} · within the value net's 5 ${pp(p.play_value_regret)} · best move played ${percent(p.play_best_chosen)}`);
    set('play-top5',percent(p.play_best_in_value_moves));
    set('play-top5-detail',`How often the side net's top ${topText(play.value_top)} hold Stockfish's best labelled move`+(c.rank_share?` · value net picks the best of its ${topText(play.value_top)} ${percent(p.value_pick_best)} (pick hinge ${percent(p.value_pick_share)} of its loss, target ${percent(c.pick_share??c.rank_share)})`:''));
    set('play-labelled',number(p.play_labelled));
    set('play-labelled-detail',`${number(p.play_buffer)} in the buffer · ${number(p.play_trained)} draws trained`);
    const games=(payload.play_elo_history||[]).filter(row=>Number.isFinite(row.elo)).map(row=>({x:row.games,y:row.elo}));
    if(Number.isFinite(p.play_elo)&&Number.isFinite(p.play_games)) games.push({x:p.play_games,y:p.play_elo});
    // Least-squares trend over the full 500-game windows; its error from non-overlapping windows only (every
    // 5th point, as history points come every 100 games), since overlapping windows share most of their games.
    const full=(payload.play_elo_history||[]).filter(row=>Number.isFinite(row.elo)&&row.window>=500);
    let trend=[],trendText='';
    if(full.length>=10){
      const fit=rows=>{const n=rows.length,mx=rows.reduce((a,r)=>a+r.games,0)/n,my=rows.reduce((a,r)=>a+r.elo,0)/n;
        const sxx=rows.reduce((a,r)=>a+(r.games-mx)**2,0),slope=rows.reduce((a,r)=>a+(r.games-mx)*(r.elo-my),0)/sxx;
        const s2=rows.reduce((a,r)=>a+(r.elo-my-slope*(r.games-mx))**2,0)/Math.max(n-2,1);
        return {slope,mx,my,se:Math.sqrt(s2/sxx)};};
      const all=fit(full),spaced=fit(full.filter((_,i)=>i%5===0));
      const x0=full[0].games,x1=full[full.length-1].games;
      trend=[{x:x0,y:all.my+all.slope*(x0-all.mx)},{x:x1,y:all.my+all.slope*(x1-all.mx)}];
      trendText=` · trend ${all.slope>=0?'+':''}${(all.slope*1e5).toFixed(1)} ± ${(spaced.se*1e5).toFixed(1)} Elo per 100k games`;
    }
    chart('play-elo-chart',games,false,null,'Elo over the last 500 finished games, by games played'+trendText,undefined,[],
          trend.length?[{points:trend,color:'#f0a35e',dash:'10 5',width:4}]:[]);
    if(trendText) $('play-elo-detail').textContent+=trendText+' (orange dashed line)';
    chart('play-regret-chart',scaled(line('play_regret')),false,range,'Regret in games',undefined,scaled(line('play_side_regret')),
          [{points:scaled(line('play_value_regret')),color:'#e8e2c4',dash:'5 4'}]);
  }
  set('dataset',`ChessBench move scores · held out: ${(c.holdout_shards||[]).slice(0,2).join(', ')}`);
  set('metric-scope','Training and held-out metrics');
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function renderStockfishRL(payload) {
  const p=payload.progress||{}, c=payload.config||{};
  const pp=value=>Number.isFinite(value)?(100*value).toFixed(2)+' pp':'—';
  const fixed=(value,digits)=>Number.isFinite(value)?value.toFixed(digits):'—';
  const state={loading:'Loading',playing:'Playing and tuning',interrupted:'Paused',completed:'Complete',failed:'Failed'};
  set('status',state[p.status]||'Waiting for the first games');
  $('status').classList.toggle('stale',p.status==='failed');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting');
  const opponents=c.opponents||[{depth:c.opponent_depth??2,share:1,elo:c.anchor_elo??1725}];
  const depths=opponents.map(o=>o.depth).join('/');
  const mix=opponents.map(o=>`depth ${o.depth} ${Math.round(100*o.share)}% (${number(o.elo)})`).join(' · ');
  set('stage-title',`Reinforcement vs ${c.opponent||'Stockfish'} depth ${depths} · training on the biggest mistakes`);
  set('architecture',`Gated 64-expert system plays with no search · every model move scored by Stockfish depth ${c.label_depth??8} over all moves · regret ≥ ${pp(c.min_regret)} is a mistake · ${c.games??8} games in parallel · rolling buffer of ${number(c.mistake_slots??2000)} mistakes + ${number(c.position_slots??8000)} other positions, newest replace oldest · continuous shuffled epochs, ${c.replay_ratio??16} game pairs per new position · half of each batch unseen dataset pairs`);
  set('loss-label','Training loss');
  set('loss',fixed(p.train_loss,5));
  set('loss-detail',`Buffer mistakes fixed ${percent(p.window_mistakes_fixed)} · game pairs ranked right ${percent(p.mistake_order_accuracy)} · dataset pair MAE ${pp(p.replay_pair_mae)}`);
  // An Elo rating updated after every game, R += K·(score − expected), against Stockfish fixed at the anchor.
  // Its noise at a steady strength is about ±1.96·√(K·400 / (2·ln 10)) — ±73 at K = 16 — whatever the score.
  const k=c.elo_k??16, margin=1.96*Math.sqrt(k*400/(2*Math.LN10));
  const faced=Object.entries(p.game_opponents||{}).map(([depth,o])=>`d${depth}: ${number(o.games)} games, ${percent(o.score??NaN)}`).join(' · ');
  set('accuracy-label',`CCRL blitz Elo · updated every game vs that game's Stockfish`);
  set('accuracy',number(p.elo));
  set('accuracy-detail',`K = ${k}, noise ± ${number(margin)} · last ${number(p.recent_games??0)} games: score ${percent(p.game_score)}${faced?' ('+faced+')':''} · win ${percent(p.game_win_rate)} · draw ${percent(p.game_draw_rate)} · loss ${percent(p.game_loss_rate)} · ${fixed(p.game_plies,0)} plies per game`);
  $('illegal-moves-card').hidden=false;
  set('legality-label',`Regret in games · last ${number(p.recent_moves??0)} model moves`);
  set('illegal-moves',pp(p.game_regret));
  set('legality-detail',`Best move ${percent(p.game_best_move)} · mistakes ${percent(p.game_mistake_rate)} · blunders ≥ 20 pp ${percent(p.game_blunder_rate)}`);
  set('positions-label','Games played');
  set('positions',number(p.games_played));
  set('unique',`Epoch ${number(p.cycle??1)} at ${percent(p.epoch_progress)} · buffer ${number(p.buffer_mistakes)} mistakes + ${number(p.buffer_positions)} positions · ${number(p.games_running)} games running`);
  const budget=p.position_budget??c.dataset_budget;
  const rate=p.recent_positions_per_second??p.positions_per_second;
  if(budget){
    set('speed',Number.isFinite(rate)?number(rate)+'/s':'—');
    set("device",`Dataset positions, last 2 min · ${fixed(p.labels_per_second,1)} game moves/s labelled · game pairs ${percent(p.game_share)} of each batch`);
    set('epoch',`${number(p.positions_trained??0)} / ${number(budget)} dataset positions`);
    const left=Math.max(0,budget-(p.positions_trained??0));
    const hours=Number.isFinite(rate)&&rate>0?left/rate/3600:NaN;
    set('epoch-count',`Learning rate ${(p.effective_lr??c.rl_lr??0).toExponential(1)} · ${number(left)} to go${Number.isFinite(hours)?` · about ${hours<1?Math.round(hours*60)+' min':fixed(hours,1)+' h'} left`:''} · ${number(p.game_pairs_trained??0)} game pairs injected`);
    $('epoch-progress').style.width=Math.min(100,100*(p.positions_trained??0)/budget)+'%';
  }else{
    set('speed',Number.isFinite(p.labels_per_second)?fixed(p.labels_per_second,1)+' moves/s':'—');
    set("device",`${(c.device||"").toUpperCase()} training · ${c.opponent_workers??"—"} opponent + ${c.label_workers??"—"} label Stockfish threads`);
    set('epoch',`${number(p.rl_steps??0)} RL steps · ${number(p.rl_pairs??0)} pairs`);
    set('epoch-count',`Learning rate ${(p.effective_lr??c.rl_lr??0).toExponential(1)} · from ${number(c.init_positions)} supervised positions`);
    $('epoch-progress').style.width='100%';
  }
  const every=c.checkpoint_seconds??300;
  set('checkpoint',`Checkpoints every ${every>=120?Math.round(every/60)+' min':Math.round(every)+' s'}`+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():'')+(Number.isFinite(p.best_elo)?` · ${p.best_file}: highest Elo ${number(p.best_elo)} after ${number(p.best_games_played)} games, epoch ${number(p.best_epoch)}, saved ${new Date(p.best_saved_at).toLocaleTimeString()}`:` · highest_elo_<elo>.pt after ${number(c.best_games??200)} games`));
  set('eta',`Held-out games regret ${pp(p.game_holdout_regret)} (start ${pp(p.base_game_holdout_regret)}) · dataset regret ${pp(p.holdout_regret)} (start ${pp(p.base_holdout_regret)})`);
  $('legality-audit').hidden=true;
  $('illegal-moves-chart-card').hidden=false;
  const series=[...(payload.events||[]),p].filter(row=>Number.isFinite(row.games_played));
  const xs=series.map(row=>row.games_played);
  const range={series,minX:xs.length?Math.min(...xs):0,maxX:xs.length?Math.max(...xs):1};
  set('chart-window-summary','Games '+number(range.minX)+' – '+number(range.maxX));
  const line=key=>series.filter(row=>Number.isFinite(row[key])).map(row=>({x:row.games_played,y:row[key]}));
  const flat=key=>Number.isFinite(p[key])&&series.length?[{x:range.minX,y:p[key]},{x:range.maxX,y:p[key]}]:[];
  const scaled=points=>points.map(point=>({...point,y:100*point.y}));
  set('loss-chart-title','Regret per model move in games');
  set('loss-legend','Green last 4,000 moves · dashed fixed held-out game positions · gold per epoch · blue start model');
  set('loss-chart-note','Win-probability points lost vs Stockfish\'s best move, in pp');
  chart('loss-chart',scaled(line('game_regret')),false,range,'Regret in games',undefined,scaled(flat('base_game_holdout_regret')),
        [{points:scaled(line('game_holdout_regret')),color:'#e8e2c4',dash:'5 4'},{points:scaled(line('cycle_regret')),color:'#e8c26a'}]);
  const bestLine=Number.isFinite(p.best_elo)&&series.length?[{x:range.minX,y:p.best_elo},{x:range.maxX,y:p.best_elo}]:[];
  set('accuracy-chart-title','CCRL blitz Elo');
  set('accuracy-legend-text',`Green rating after every game, from game ${number(c.best_games??200)} · blue highest saved`);
  set('accuracy-chart-note',`R += ${k} · (score − 1 / (1 + 10^((opponent − R) / 400))) per game · opponents ${mix}`);
  // From the warm-up on: the first games only walk the rating down from the anchor.
  chart('accuracy-chart',line('elo').filter(point=>point.x>=(c.best_games??200)),false,range,'Elo rating',undefined,bestLine);
  set('legality-chart-title','Dataset regret (forgetting check)');
  set('legality-legend-text','Green held-out ChessBench positions · blue before RL');
  set('legality-chart-note','Regret of the chosen move on the held-out dataset positions');
  chart('illegal-moves-chart',scaled(line('holdout_regret')),false,range,'Dataset regret',undefined,scaled(flat('base_holdout_regret')));
  set('dataset',`Opponents ${c.opponent||'Stockfish'} ${mix} · depth 2 assumed 1725 CCRL blitz, depths 1 and 3 measured against it · labels depth ${c.label_depth??8}, p = sigmoid(${c.win_scale} · cp)`);
  set('metric-scope','Games, held-out games and held-out dataset');
  const cycles=payload.cycles||[];
  $('rl-cycles').hidden=false;
  set('rl-cycles-explainer',`Playing and training never stop. ${c.games??8} games run in parallel against Stockfish, each at a depth drawn from ${mix}; Stockfish depth ${c.label_depth??8} scores every model move, and losing ≥ ${pp(c.min_regret)} of win probability is a mistake. Scored positions enter a rolling buffer of ${number(c.mistake_slots??2000)} mistakes and ${number(c.position_slots??8000)} other positions, each new one replacing the oldest of its kind. Training runs shuffled epochs over the buffer, one after another, at ${c.replay_ratio??16} game pairs per new position so each is trained about that often while buffered: a mistake as (best move vs the chosen move), any other position as (best move vs a random other) so good choices are kept. "Fixed" = share of the buffer's mistakes the model now ranks below the best move. Held-out games are never trained on; start: regret ${pp(p.base_game_holdout_regret)}, dataset ${pp(p.base_holdout_regret)}. Newest 20 epochs.`);
  const cell=text=>{const td=document.createElement('td');td.textContent=text;return td;};
  const minutes=value=>Number.isFinite(value)?(value/60).toFixed(1)+' min':'—';
  const rows=cycles.slice(-20).reverse().map(row=>{
    const tr=document.createElement('tr');
    const head=document.createElement('th');head.setAttribute('scope','row');head.textContent=String(row.cycles_completed);
    tr.append(head,cell(number(row.cycle_games)),cell(percent(row.cycle_score)),cell(number(row.elo)),cell(pp(row.cycle_regret)),cell(percent(row.cycle_blunder_rate)),
      cell(number(row.cycle_mistakes)),cell(number(row.cycle_train_steps)),cell(percent(row.window_mistakes_fixed)),
      cell(pp(row.game_holdout_regret)),cell(pp(row.holdout_regret)),cell(minutes(row.cycle_seconds)));
    return tr;
  });
  if(!rows.length){const tr=document.createElement('tr');const td=cell(`First epoch over the buffer: ${percent(p.epoch_progress)}`);td.colSpan=12;tr.append(td);rows.push(tr);}
  $('rl-cycle-rows').replaceChildren(...rows);
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}

function render(payload) {
  latestPayload = payload;
  const p=payload.progress||{}, c=payload.config||{}, epochs=payload.epochs||[];
  const materialResults=payload.material_cluster_results||[];
  $('material-results').hidden=!materialResults.length;
  if(materialResults.length) {
    const rows=materialResults.map(({cluster,final_score_mae})=>{
      const row=document.createElement('tr');
      const label=document.createElement('th');
      label.setAttribute('scope','row');
      label.textContent=String(cluster);
      const score=document.createElement('td');
      score.textContent=Number.isFinite(final_score_mae)?`${(100*final_score_mae).toFixed(2)} pp`:'—';
      row.append(label,score);
      return row;
    });
    $('material-result-rows').replaceChildren(...rows);
  }
  $('rl-cycles').hidden=true;
  if(c.architecture==='expert-stockfish-rl'){
    renderStockfishRL(payload);
    return;
  }
  if(c.architecture==='move-value-residual-experts80x10-top3-bins32-moves'){
    renderSideMoves(payload);
    return;
  }
  if(['move-value-gated-experts256x64','move-value-residual-experts32x12-bins32','move-value-residual-experts80x10-top3-bins32'].includes(c.architecture)){
    renderExpertSystem(payload);
    return;
  }
  if(c.architecture==='move-value-cluster-system'){
    renderClusterSystem(payload);
    return;
  }
  if(['move-value-delta128','move-value-delta64-gated','move-value-delta64-shared','move-value-delta64-scalar','move-value-delta128-pieces','move-value-delta128-pieces-layernorm','move-value-delta128-pieces-binned'].includes(c.architecture)){
    renderValueDelta(payload);
    return;
  }
  if(['permissive-policy64','permissive-policy64-14','permissive-policy64-16','permissive-policy64-32','permissive-policy64-aux8-11','permissive-policy64-22'].includes(c.architecture)){
    renderPermissivePolicy(payload);
    return;
  }
  if(c.architecture==='position-reconstruction32'){
    renderReconstruction(payload);
    return;
  }
  if(c.architecture==='stockfish-source-audit'){
    renderStockfishAudit(payload);
    return;
  }
  if(c.architecture==='stockfish-side-finetune'){
    renderStockfishSide(payload);
    return;
  }
  const latest=payload.latest_epoch||epochs[epochs.length-1]||{};
  const chessbench=c.training_stage==='chessbench_legal_list';
  const isRL=(p.training_stage||c.training_stage)==='legality_rl';
  const deepArchitecture=p.architecture||c.architecture;
  const isDeep=['deep36','deep68','deep68-wide'].includes(deepArchitecture);
  const isLegalProbe=deepArchitecture==='legal-list-probe';
  const givenSourceDestination=deepArchitecture==='destination-resnet32';
  const isDestination=deepArchitecture==='legal-list-destination32'||givenSourceDestination;
  const mixedDestination=isDestination&&c.destination_objective==='mixed';
  const isSourceSide=deepArchitecture==='legal-list-source32-side';
  const isSource=deepArchitecture==='legal-list-source32'||isSourceSide||deepArchitecture==='legal-list-destination32';
  const sourceLegalityOnly=isSource&&c.source_loss_weights?.recorded_source===0;
  const jointHeads=(isSourceSide||isDestination)&&Boolean(c.source_head_weights);
  const isLegalWide=deepArchitecture==='legal-list-wide'||isSource;
  const isLegalList=deepArchitecture==='legal-list10'||isLegalProbe||isLegalWide;
  const depth=c.config?.blocks??(deepArchitecture==='deep36'?36:68);
  const width=c.config?.width??(deepArchitecture==='deep68-wide'?64:16);
  const finalPair=`${depth-4}/${depth}`;
  const boardAttention=c.config?.feedback==='board';
  const feedbackText=c.config?.board_pool_weight?' · board + selection feedback':boardAttention?' · board attention':'';
  const topChoiceWeights=c.top_choice_weights;
  const equalObjectiveWeights=c.objective_weights?.prediction===1&&c.objective_weights?.legality===1;
  const t=p.training||latest.training||{};
  const legalList=p.legal_list||latest.legal_list||{};
  const source=p.source||latest.source||{};
  const sideSource=p.side_source||latest.side_source||{};
  const destination=p.destination||latest.destination||{};
  set('stage-title',givenSourceDestination?'Training destinations from your recorded source squares.':mixedDestination?'Learning your destinations and legal choices.':isDestination?'Training two destination heads on the selected source square.':jointHeads?'Training both source heads with the original source tail unfrozen.':isSourceSide?'Training a parallel source head on frozen 32D features.':isSource?'Learning your source square and the complete legal move list.':isLegalProbe?'Decoding legality from the frozen 64D representation.':isLegalList?'Learning the complete legal move list.':isDeep?`${depth} blocks. Final output in focus.`:isRL?'Reinforcing legal moves.':'Your games. One small network.');
  set('architecture',isLegalProbe?'Frozen 64D encoder · four 512→128→512 blocks · 4,096 move labels':isLegalList?'64 dimensions · 10 residual blocks · 4,096 move labels':isDeep?`${width} dimensions · ${depth} residual blocks${feedbackText} · final pair ${finalPair}`:'12 dimensions · 30 residual blocks · conditional moves');
  const destinationLossLabel=mixedDestination?'Combined destination loss':'Destination legality loss';
  set('loss-label',isDestination?destinationLossLabel:sourceLegalityOnly?'Legality loss':isSource||isDeep?'Combined loss':isLegalList?'Legal list loss':isRL?'RL loss':'Training loss');
  if(isLegalWide){
    const encoderWidth=c.config?.width??32;
    const encoderBottleneck=c.config?.bottleneck??8;
    const decoderWidth=number(c.config?.head_width??1024);
    const decoderBottleneck=number(c.config?.decoder_bottleneck??256);
    const decoder=c.config?.decoder_hidden_widths
      ? `MLP decoder ${[encoderWidth,...c.config.decoder_hidden_widths,4096].map(number).join('→')}`
      : `${c.config?.decoder_blocks??12} decoder blocks of ${decoderWidth}→${decoderBottleneck}→${decoderWidth} · 4,096 move labels`;
    const sourceBranch=isDestination?' · Source-weighted board · two destination blocks · small and parallel heads':isSourceSide?` · Source head ${(c.config?.source_side_widths??[32,256,1024,256,64]).map(number).join('→')} · 64-way softmax`:isSource?' · 14 + 2 source blocks · 64-way softmax':'';
    set('architecture',`${c.config?.blocks??10} encoder blocks of ${encoderWidth}→${encoderBottleneck}→${encoderWidth} · ${decoder}${sourceBranch}`);
  }
  if(givenSourceDestination) set('architecture',`32D board + source embedding · ${c.config?.destination_blocks??8} blocks of 32→8→32 · helper at block ${c.config?.destination_side_block??3}`);
  if(chessbench){
    set('stage-title',c.shuffle?'Learning legal move lists with shuffled ChessBench shards':'Learning legal move lists from played Lichess games');
    set('loss-label','Combined legal list loss');
  }
  set('loss-detail',isLegalList?'Balanced binary cross-entropy':c.auxiliary_legality?'Recorded moves and legality · equal weight':c.legality_teacher?'Recorded moves and legal alternatives · equal weight':equalObjectiveWeights?'Recorded moves and top-choice legality · equal weight':topChoiceWeights?`Recorded moves + illegal top choice (${topChoiceWeights.from} from / ${topChoiceWeights.to} to)`:deepArchitecture==='deep68-wide'?'Recorded moves + 0.1 × final legality':isDeep?'All weighted losses actually optimized':isRL?'Separate source + destination penalties':'Four coordinate cross entropies');
  if(c.list_loss_weights) set('loss-detail','Balanced label loss + precision + exact list');
  if(chessbench&&Number.isFinite(p.max_abs_logit)){
    set('loss-detail',`Balanced label loss + precision + exact list · Max |logit| ${p.max_abs_logit.toPrecision(3)}`);
  }
  if(mixedDestination){
    const weights=c.destination_loss_weights??{recorded:0.5,legality:0.5};
    set('loss-detail',weights.recorded===0.5&&weights.legality===0.5?'50% recorded destination · 50% legality':`${weights.recorded}× recorded destination · ${weights.legality}× legality`);
  }
  else if(isDestination) set('loss-detail','Small head + weighted parallel head');
  else if(sourceLegalityOnly) set('loss-detail','Legal list loss + weighted illegal-source penalty');
  else if(isSource) set('loss-detail',Number.isFinite(p.legal_list_loss)?`Legal list loss ${p.legal_list_loss.toPrecision(4)} · plus source losses`:'Legal list loss + recorded source + illegal source');
  set('accuracy-label',isLegalList?'Exact legal list':isDeep?'Output training accuracy':isRL?'Raw illegal moves':'Move accuracy');
  set('accuracy-detail',isLegalList?'All 4,096 labels correct':isDeep?`Final ${finalPair} pair · exact recorded move`:isRL?'Greedy prediction · before legal filtering':'Source + conditioned destination');
  if(isSource&&p.verified_legal_list) set('accuracy-detail',`Fixed weights verified on all training positions · ${exactPercent(p.verified_legal_list.exact_match)}`);
  if(chessbench) set('accuracy-detail',`All 4,096 labels correct · Top move legal ${percent(legalList.top_move_legal)}`);
  set('positions-label',isRL?'RL positions processed':'Positions processed');
  set('loss-chart-title',isDestination?destinationLossLabel:sourceLegalityOnly?'Legality loss':isSource?'Recorded-source loss':isDeep?'Combined loss':isLegalList?'Legal list loss':isRL?'RL loss':'Loss');
  set('loss-legend',isRL?'Reinforcement':'Training');
  set('accuracy-chart-title',isLegalList?'Exact legal list':isDeep?'Output training accuracy':isRL?'Raw illegal moves':'Move accuracy');
  set('accuracy-legend-text',isRL?'Illegal':'Training');
  $('accuracy-legend').classList.toggle('illegal',isRL);
  $('accuracy').classList.toggle('red',isRL);
  set('accuracy-chart-note',isLegalList?'Positions with no missing or extra moves':isDeep?`Final ${finalPair} output matches the recorded next move`:isRL?'Percent of raw greedy moves that violate the rules':'Exact recorded move · before legal filtering');
  $('illegal-moves-card').hidden=!(isDeep||isLegalList);
  $('illegal-moves-chart-card').hidden=!(isDeep||isLegalList)||isSource;
  $('recall-chart-card').hidden=!isLegalList||isSource;
  for(const id of ['source-illegal-card','source-illegal-chart-card']) $(id).hidden=!isSource;
  for(const id of ['source-accuracy-card','source-accuracy-chart-card']) $(id).hidden=!isSource||sourceLegalityOnly;
  for(const id of ['side-illegal-card','side-illegal-chart-card']) $(id).hidden=!jointHeads;
  for(const id of ['destination-illegal-card','destination-side-illegal-card','destination-illegal-chart-card','destination-side-illegal-chart-card']) $(id).hidden=!isDestination;
  for(const id of ['destination-accuracy-card','destination-side-accuracy-card','destination-accuracy-chart-card']) $(id).hidden=!mixedDestination;
  for(const id of ['accuracy-card','accuracy-chart-card']) $(id).hidden=givenSourceDestination;
  set('destination-accuracy',percent(destination.accuracy));
  set('destination-side-accuracy',percent(destination.side_accuracy));
  set('destination-source-match',givenSourceDestination?`${number(destination.labelled_positions)} recorded destinations`:Number.isFinite(destination.source_match_rate)?`${percent(destination.source_match_rate)} of sources matched your choice`:'Among matching source squares');
  set('destination-side-accuracy-detail',givenSourceDestination?'Given your recorded source':'Among matching source squares');
  set('destination-illegal',exactPercent(destination.illegal_rate));
  set('destination-side-illegal',exactPercent(destination.side_illegal_rate));
  set('destination-eligible',Number.isFinite(destination.eligible_positions)?`${number(destination.eligible_positions)} legal selected sources`:'Among legal selected sources');
  for(const id of ['source-illegal-label','source-illegal-title']) set(id,jointHeads?'Original head illegal source %':'Illegal source %');
  set('side-illegal',exactPercent(sideSource.illegal_rate));
  const sideLoss=p.side_legality_loss??latest.side_legality_loss;
  set('side-loss-detail',jointHeads&&Number.isFinite(sideLoss)?`Legality loss ${+sideLoss.toPrecision(5)} · weight ${c.source_head_weights.side}`:'Parallel head legality loss');
  set('source-accuracy',percent(source.accuracy));
  set('source-illegal',exactPercent(source.illegal_rate));
  if(isSource){
    const fromLoss=p.source_loss??latest.source_loss;
    set('source-accuracy-detail',Number.isFinite(fromLoss)?`Recorded-source loss ${fromLoss.toPrecision(4)}`:'Top square matches your recorded source');
  }
  set('legality-label',isLegalList?'Legal move precision':'Output illegal top choices');
  set('legality-detail',isLegalList?'Recall '+percent(legalList.recall):'Invalid source or destination');
  set('legality-chart-title',isLegalList?'Legal move precision':'Output illegal top choices');
  set('legality-legend-text',isLegalList?'Training':'Raw moves');
  set('legality-chart-note',isLegalList?'Share of predicted moves that really are legal':'Invalid source or illegal destination from that source');
  $('legality-legend').classList.toggle('illegal',!isLegalList);
  $('illegal-moves').classList.toggle('red',!isLegalList);
  $('metric-cards').classList.toggle('deep',isDeep||isLegalList);
  $('metric-charts').classList.toggle('deep',isDeep);
  $('legality-audit').hidden=isDeep||isLegalList||givenSourceDestination;
  const statuses={training:'Training',checking_moves:'Checking moves',completed:'Completed',failed:'Failed',interrupted:'Interrupted',waiting_data:'Waiting for next shard'};
  const stale=payload.heartbeat_age_seconds>30 && ['training','checking_moves'].includes(p.status);
  set('status',stale?'No recent updates':statuses[p.status]||'Waiting for trainer');
  $('status').classList.toggle('stale',stale||p.status==='failed'||p.status==='interrupted');
  set('heartbeat',p.updated_at?'Updated '+new Date(p.updated_at).toLocaleTimeString():'Waiting for the trainer to write metrics');
  const loss=p.train_loss??latest.train_loss;
  set('loss',Number.isFinite(loss)?loss.toFixed(4):'—');
  set('accuracy',isSource?exactPercent(legalList.exact_match):percent(isLegalList?legalList.exact_match:isRL?(p.raw_illegal_rate??latest.raw_illegal_rate):t.move_accuracy));
  set('illegal-moves',percent(isLegalList?legalList.precision:p.raw_illegal_rate??latest.raw_illegal_rate));
  set('positions',number(p.positions_trained??latest.positions_trained));
  set('unique',number(p.unique_positions??c.train_samples)+(isRL?' existing training positions':' positions per full epoch'));
  set('speed',Number.isFinite(p.positions_per_second)?number(p.positions_per_second)+'/s':'—');
  set('device',isDeep&&!c.parameters?`${width} dimensions · ${depth} blocks`:(p.device||c.device||'CPU').toUpperCase()+' · '+number(c.parameters)+' parameters');
  const epoch=isRL?(p.step??latest.step??0):(p.epoch||latest.epoch);
  const target=isRL?(p.steps||c.steps):(p.epochs||c.epochs);
  set('epoch',isRL?'RL update '+number(epoch)+' / '+number(target):epoch?'Epoch '+epoch+' / '+target:'Waiting for training');
  const done=isRL?(p.positions_trained||0):(p.epoch_positions||0);
  const total=isRL?(target*c.batch_size||1):(p.positions_per_epoch||c.train_samples||1);
  $('epoch-progress').style.width=Math.min(100,done/total*100)+'%';
  set('epoch-count',isDeep&&!c.train_samples?'No training started':number(done)+' / '+number(total)+' positions');
  const interval=(p.checkpoint_seconds||c.checkpoint_seconds||300)/60;
  set('checkpoint','Checkpoints every '+interval+' min + final save'+(p.checkpoint_at?' · last '+new Date(p.checkpoint_at).toLocaleTimeString():''));
  const remaining=isRL?Math.max(0,((target||0)-(epoch||0))*(c.batch_size||0)):((target||0)-(epoch||1))*total+total-done;
  set('eta',p.status==='interrupted'&&payload.next_training?.destination_objective==='legality'?'Paused · legality-only on resume':p.status==='completed'?'Run complete':p.positions_per_second?'About '+Math.max(1,Math.ceil(remaining/p.positions_per_second/60))+' min remaining':'');
  if(chessbench){
    set('unique',`${number(p.available_rows)} downloaded position rows`);
    const completed=p.completed_shards??p.shard??0;
    set('epoch',p.status==='completed'?'Pass complete':`Shard ${number(Math.min(completed+1,c.total_shards))} / ${number(c.total_shards)}`);
    set('epoch-count',`${p.active_file?p.active_file+' · ':''}${number(p.available_shards)} verified shards available`);
    $('epoch-progress').style.width=Math.min(100,completed/c.total_shards*100)+'%';
    set('eta',`${c.from_scratch?'From scratch · ':''}Learning rate ${c.lr}`);
  }
  const events=(payload.events||[]).filter(e=>Number.isFinite(e.train_loss));
  const history=epochs.map(e=>({...e,positions_trained:e.positions_trained??(isRL?e.step*(c.batch_size||1):e.epoch*(c.train_samples||1))}));
  const current=Number.isFinite(p.train_loss)?[p]:[];
  const series=[...new Map([...history,...events,...current].map(e=>[e.positions_trained,e])).values()].sort((a,b)=>a.positions_trained-b.positions_trained);
  const range=ChessChartRange.selectRange(series,rangeSelect.value,p.positions_trained);
  set('chart-window-summary',number(range.minX)+' – '+number(range.maxX)+' positions');
  const lossSeries=sourceLegalityOnly?range.series.filter(e=>e.positions_trained>(c.objective_changed_at_position??0)):range.series;
  chart('loss-chart',lossSeries.map(e=>({x:e.positions_trained,y:isSource&&!sourceLegalityOnly&&!isDestination?e.source_loss:e.train_loss})),false,range,isDestination?`${destinationLossLabel} over processed positions`:sourceLegalityOnly?'Legality loss over processed positions':isSource?'Recorded-source loss over processed positions':isRL?'Legality reinforcement loss over RL positions processed':null);
  chart('accuracy-chart',range.series.map(e=>({x:e.positions_trained,y:isLegalList?e.legal_list?.exact_match:isRL?e.raw_illegal_rate:e.training?.move_accuracy})),true,range,isLegalList?'Exact legal move lists over processed positions':isRL?'Percentage of illegal raw moves over RL positions processed':null,isRL?'#f3a192':'#a4e58b');
  if(isDeep) chart('illegal-moves-chart',range.series.map(e=>({x:e.positions_trained,y:e.raw_illegal_rate})),true,range,'Percentage of illegal top moves over processed positions','#f3a192');
  if(isSource){
    if(!sourceLegalityOnly) chart('source-accuracy-chart',range.series.map(e=>({x:e.positions_trained,y:e.source?.accuracy})),true,range,'Recorded source accuracy over processed positions');
    chart('source-illegal-chart',range.series.map(e=>({x:e.positions_trained,y:e.source?.illegal_rate})),true,range,'Percentage of illegal source choices over processed positions','#f3a192');
  }
  if(jointHeads) chart('side-illegal-chart',range.series.map(e=>({x:e.positions_trained,y:e.side_source?.illegal_rate})),true,range,'Percentage of illegal parallel head source choices over processed positions','#f3a192');
  if(isDestination){
    chart('destination-illegal-chart',range.series.map(e=>({x:e.positions_trained,y:e.destination?.illegal_rate})),true,range,'Percentage of illegal small head destinations given a legal source','#f3a192');
    chart('destination-side-illegal-chart',range.series.map(e=>({x:e.positions_trained,y:e.destination?.side_illegal_rate})),true,range,'Percentage of illegal parallel head destinations given a legal source','#f3a192');
  }
  const destinationAccuracyNote=givenSourceDestination?'Small head accuracy given your recorded source':'Small head accuracy when the source matches your move';
  set('destination-accuracy-note',destinationAccuracyNote);
  if(mixedDestination) chart('destination-accuracy-chart',range.series.map(e=>({x:e.positions_trained,y:e.destination?.accuracy})),true,range,destinationAccuracyNote);
  if(isLegalList){
    chart('illegal-moves-chart',range.series.map(e=>({x:e.positions_trained,y:e.legal_list?.precision})),true,range,'Legal move precision over processed positions');
    chart('recall-chart',range.series.map(e=>({x:e.positions_trained,y:e.legal_list?.recall})),true,range,'Legal move recall over processed positions');
  }
  set('loss-chart-note',mixedDestination&&givenSourceDestination?'Positions with no recorded destination train on legality alone':mixedDestination?'Recorded destination loss applies when your source square matches':isDestination?'Each penalty uses the legal destinations for the selected source square':sourceLegalityOnly?'Legal list loss plus the weighted illegal-source penalty':isSource?'64-way softmax cross-entropy on your recorded source square':c.auxiliary_legality?'Legality combines top choices and legal masks decoded from board embeddings':c.intermediate_top_choice_weights?'Intermediate pairs each get 1/10 of the final legality weights':isDeep?'Combined objective · prediction + weighted legality':isRL&&Number.isFinite(p.from_loss)&&Number.isFinite(p.to_loss)?'From: '+p.from_loss.toFixed(4)+' · To: '+p.to_loss.toFixed(4):'Cumulative positions processed');
  $('audit-examples').hidden=isRL;
  if(isRL){
    set('audit-title','Source and destination legality');
    set('audit-note','Raw choices on training positions, before legal move filtering.');
    set('sample-count',number(c.batch_size)+' positions per update');
    set('audit-first-label','Illegal source choices');set('raw-legal',percent(p.raw_from_illegal_rate));
    set('audit-first-detail','Source has no legal move');
    set('audit-second-label','Illegal destinations');set('selected-legal',percent(p.raw_to_illegal_rate_given_valid_from));
    set('audit-second-detail','Among valid source choices');$('selected-legal').classList.remove('green');
    set('audit-third-label','Illegal probability mass');set('selected-accuracy',percent(Number.isFinite(p.legal_probability)?Math.max(0,1-p.legal_probability):undefined));
    set('audit-third-detail','Total policy probability on illegal moves');
  }else{
  const legality=p.legality||latest.legality;
  if(legality){
    set('raw-legal',percent(legality.raw_legal_rate));set('selected-legal',percent(legality.selected_legal_rate));
    set('selected-accuracy',percent(legality.selected_move_accuracy));
    set('sample-count',number(legality.positions_checked)+' training positions checked');
    const rows=legality.examples.map(example=>{
      const row=document.createElement('tr');row.title=example.fen;
      const values=[number(example.position_index),example.recorded_move,example.raw_move,example.raw_legal?'Yes':'No',example.selected_move,example.selected_legal?'Yes':'No'];
      values.forEach((value,i)=>{const cell=document.createElement('td');cell.textContent=value;
        if([1,2,4].includes(i))cell.className='move';
        if(i===3)cell.className=example.raw_legal?'green':'red';if(i===5)cell.className=example.selected_legal?'green':'red';row.append(cell);});
      return row;
    });$('examples').replaceChildren(...rows);
  }
  }
  set('dataset',isDeep&&!c.train_samples?`Prepared ${depth}-block network · training has not started`:isRL?number(c.train_samples)+' existing '+(c.player||'simsim314')+' positions · legality rewards only':number(c.train_games)+' games · all '+(c.player||'simsim314')+' moves · no held-out positions');
  if(chessbench){
    set('dataset','ChessBench · played Lichess games · queen-only promotions');
    set('metric-scope','Training metrics and fixed validation');
    const validation=p.validation;
    $('legality-audit').hidden=!validation;
    $('audit-examples').hidden=true;
    if(validation){
      set('audit-title','Held-out ChessBench positions');
      set('audit-note','The same positions are evaluated every minute.');
      set('sample-count',number(validation.positions)+' held out');
      set('audit-first-label','Exact legal list');
      set('raw-legal',percent(validation.exact_match));
      set('audit-first-detail',`Starting checkpoint ${percent(p.validation_baseline?.exact_match)}`);
      set('audit-second-label','Legal move precision');
      set('selected-legal',percent(validation.precision));
      set('audit-second-detail',`Recall ${percent(validation.recall)}`);
      set('audit-third-label','Top move legal');
      set('selected-accuracy',percent(validation.top_move_legal));
      set('audit-third-detail','Highest-scoring move before filtering');
    }
  }
  $('error').hidden=!p.error;if(p.error)set('error',p.error);
}
async function poll(){
  try{const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw new Error('Dashboard response '+response.status);render(await response.json());}
  catch(error){set('status','Disconnected');set('heartbeat',error.message);$('status').classList.add('stale');}
  setTimeout(poll,1000);
}
poll();
