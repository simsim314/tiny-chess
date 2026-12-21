const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ChessChartRange = require('../chess_tiny/dashboard/chart-range.js');

function dashboard() {
  class Element {
    constructor(tag='div') {
      this.tag=tag; this.textContent=''; this.children=[]; this.attributes={}; this.hidden=false;
      this.style={}; this.value='50000000';
      this.options=['10000000','50000000','100000000','all'].map(value=>({value}));
      const values=new Set();
      this.classList={values,toggle:(key,on)=>on?values.add(key):values.delete(key),
        add:key=>values.add(key),remove:key=>values.delete(key)};
    }
    setAttribute(key,value){this.attributes[key]=value;}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;}
    addEventListener(){}
  }
  const elements=new Map();
  const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
    createElement:tag=>new Element(tag),createElementNS:(_,tag)=>new Element(tag)};
  const context={document,ChessChartRange,localStorage:{getItem:()=>null,setItem(){}},
    fetch:()=>new Promise(()=>{}),setTimeout(){},console};
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../chess_tiny/dashboard/app.js'),'utf8'),context);
  return {render:context.render,renderWeightComparison:context.renderWeightComparison,renderPolicyBranches:context.renderPolicyBranches,elements};
}

test('material queue shows final score MAE in win-probability points',()=>{
  const {render,elements}=dashboard();
  const config={architecture:'move-value-delta128-pieces-binned',score_only:true,material_cluster:1,
    bins:10,position_budget:100000000,device:'cpu',lr:.001,terminal_lr:.0001};
  render({config,progress:{positions_trained:1000000,status:'training'},
    material_cluster_series:{completed:[13,19],total:30},
    material_cluster_results:[{cluster:13,final_score_mae:.103384},{cluster:19,final_score_mae:.085928}]});
  assert.equal(elements.get('material-results').hidden,false);
  assert.deepEqual(elements.get('material-result-rows').children.map(row=>row.children.map(cell=>cell.textContent)),
    [['13','10.34 pp'],['19','8.59 pp']]);
  render({config,progress:{positions_trained:1000000,status:'training'}});
  assert.equal(elements.get('material-results').hidden,true);
});

test('resuming material training shows cache progress and the saved metrics',()=>{
  const {render,elements}=dashboard();
  render({config:{architecture:'move-value-delta128-pieces-binned',score_only:true,material_cluster:15,
    bins:10,position_budget:100000000,data_sources:816,device:'cuda',lr:.001,terminal_lr:.0001},
    progress:{status:'loading',positions_trained:85273892,shards_loaded:43},
    events:[{positions_trained:85273892,train_loss:.01261,value_score_mae:.071746,value_score_accuracy:.52734},
      {positions_trained:86000000,train_loss:.01}]});
  assert.equal(elements.get('status').textContent,'Rebuilding replay cache');
  assert.equal(elements.get('unique').textContent,'43 / 816 shards restored');
  assert.equal(elements.get('illegal-moves').textContent,'7.17 pp');
  assert.equal(elements.get('loss').textContent,'0.01261');
  assert.match(elements.get('loss-detail').textContent,/Last saved training window/);
  assert.match(elements.get('epoch-count').textContent,/Resume learning rate 1\.473e-4/);
  assert.equal(elements.get('speed').textContent,'—');
});

test('branch dashboard presents eight pairs and changes the combined chart metric',()=>{
  const {renderPolicyBranches,elements}=dashboard();
  const progress={positions_trained:2000000,source_branch_illegal_rates:Array(8).fill(.001),
    destination_branch_illegal_rates:Array(8).fill(.002),source_branch_losses:Array(8).fill(.003),
    destination_branch_losses:Array(8).fill(.004)};
  const config={source_ensemble:true,lr:1e-4,destination_branch_lr_factors:[1,1.1,1.2,1.3,.9,.8,.7,.2]};
  const range={minX:1000000,maxX:2000000,series:[progress]};
  const metric={value:'illegal_rates'};
  elements.set('ensemble-metric',metric);
  renderPolicyBranches(progress,config,range);
  const rows=elements.get('destination-ensemble-rows').children;
  assert.equal(rows.length,8);
  assert.deepEqual(rows[0].children.slice(2).map(node=>node.textContent),['0.1%','0.003000','0.2%','0.004000']);
  let svg=elements.get('ensemble-chart').children[0];
  assert.equal(svg.children.filter(node=>node.tag==='path').length,16);
  assert.match(svg.attributes['aria-label'],/Illegal choice percentages/);
  metric.value='losses';
  renderPolicyBranches(progress,config,range);
  svg=elements.get('ensemble-chart').children[0];
  assert.equal(svg.children.filter(node=>node.tag==='path').length,16);
  assert.match(svg.attributes['aria-label'],/Legality losses/);
});

test('EMA comparison shows and graphs the paired source and destination rates',()=>{
  const {renderWeightComparison,elements}=dashboard();
  const ema_probe={positions:131072,positions_trained:405000000,
    live:{illegal_source:.0006,illegal_destination:.0004,loss:.003},
    ema:{illegal_source:.0005,illegal_destination:.0003,loss:.002},
    latest:{live:{illegal_source:.0008,illegal_destination:.0002,loss:.006},
      ema:{illegal_source:.0004,illegal_destination:.0003,loss:.004}}};
  renderWeightComparison({progress:{ema_probe},config:{ema_decay:.999,ema_probe_updates:25,ema_probe_sample:10000}},
    400000000,{minX:1000000,maxX:5000000});
  assert.equal(elements.get('raw-legal').textContent,'EMA 0.05%');
  assert.equal(elements.get('audit-first-detail').textContent,'Live 0.06% · Latest draw EMA 0.04%, live 0.08%');
  assert.equal(elements.get('selected-legal').textContent,'EMA 0.03%');
  assert.equal(elements.get('ema-overview').children[0],elements.get('legality-audit'));
  for(const id of ['ema-source-chart','ema-destination-chart']) {
    const lines=elements.get(id).children[0].children.filter(node=>node.tag==='path');
    assert.deepEqual(lines.map(node=>node.attributes.stroke),['#8bb9ee','#a4e58b']);
  }
});

test('loss-weighted comparison shows the group count and recent-position rates',()=>{
  const {renderWeightComparison,elements}=dashboard();
  const probe={positions:10000,groups:12,snapshots:240,positions_trained:2000000,
    average:{illegal_source:.0001,illegal_destination:.0002,loss:.002},
    live:{illegal_source:.0002,illegal_destination:.0003,loss:.003}};
  renderWeightComparison({progress:{weight_average_probe:probe},
    config:{weight_average_every:1,weight_average_test_every:250,weight_average_group_size:20}},
    0,{minX:1000000,maxX:2000000});
  assert.equal(elements.get('audit-title').textContent,'Loss-weighted average versus live weights');
  assert.equal(elements.get('sample-count').textContent,'10,000 recent training positions · 12 groups · 240 snapshots');
  assert.equal(elements.get('raw-legal').textContent,'Average 0.01%');
  assert.equal(elements.get('audit-first-detail').textContent,'Live 0.02%');
});

test('fixed holdout plots the first averaged check and reports the best saved total',()=>{
  const {renderWeightComparison,elements}=dashboard();
  const baseline={illegal_source:.00004,illegal_destination:.00003,illegal_choices:70};
  const average={illegal_source:.00003,illegal_destination:.00002,illegal_choices:50};
  const progress={positions_trained:400040960,weight_average_probe:{positions:1000000,positions_trained:400040960,
    groups:1,snapshots:20,baseline,average,best:average,best_saved:true}};
  renderWeightComparison({progress,config:{weight_average_every:1,weight_average_group_size:20,
    weight_average_test_every:20,weight_average_holdout_positions:1000000,weight_average_pull:.001}},
    400000000,{minX:1000000,maxX:1000000});
  assert.equal(elements.get('audit-title').textContent,'Averaged weights on the fixed holdout');
  assert.match(elements.get('audit-note').textContent,/Live pull 0\.1% per update/);
  assert.equal(elements.get('audit-third-detail').textContent,'Starting checkpoint 70 · Best saved 50');
  assert.equal(elements.get('ema-source-chart').children[0].tag,'svg');
});

test('deep dashboard shows optimized combined loss and final-output metrics only',()=>{
  const {render,elements}=dashboard();
  const progress={architecture:'deep36',status:'training',epoch:1,epochs:20,
    positions_trained:256,train_loss:2,final_loss:.4,
    illegal_probability_mass:.375,raw_illegal_rate:.125,training:{move_accuracy:.625},
    exits:[{illegal_probability_mass:.99,raw_illegal_rate:.98,move_accuracy:0}]};
  render({progress,config:{architecture:'deep36',train_samples:1000,parameters:204640},epochs:[progress]});
  assert.equal(elements.get('loss-label').textContent,'Combined loss');
  assert.match(elements.get('architecture').textContent,/36 residual blocks.*32\/36/);
  assert.equal(elements.get('loss').textContent,'2.0000');
  assert.equal(elements.get('accuracy').textContent,'62.5%');
  assert.equal(elements.get('illegal-moves').textContent,'12.5%');
  assert.equal(elements.has('illegal-mass'),false);
  assert.equal(elements.get('legality-audit').hidden,true);
  for(const id of ['loss-chart','accuracy-chart','illegal-moves-chart'])
    assert.equal(elements.get(id).children[0].tag,'svg');
  assert.match(elements.get('illegal-moves-chart').children[0].attributes['aria-label'],/illegal top moves/);
});

test('prepared deep dashboard has no fabricated training metrics',()=>{
  const {render,elements}=dashboard();
  render({progress:{},config:{architecture:'deep36'},epochs:[],events:[]});
  for(const id of ['loss','accuracy','illegal-moves']) assert.equal(elements.get(id).textContent,'—');
  assert.equal(elements.get('epoch-count').textContent,'No training started');
  assert.equal(elements.get('illegal-moves-card').hidden,false);
});

test('legal list dashboard shows exact match, precision, and recall',()=>{
  const {render,elements}=dashboard();
  render({progress:{architecture:'legal-list10',status:'training',positions_trained:256,train_loss:.25,
    legal_list:{precision:.8,recall:.9,exact_match:.3}},config:{architecture:'legal-list10'}});
  assert.equal(elements.get('accuracy').textContent,'30.0%');
  assert.equal(elements.get('illegal-moves').textContent,'80.0%');
  assert.equal(elements.get('legality-detail').textContent,'Recall 90.0%');
  assert.equal(elements.get('recall-chart-card').hidden,false);
  assert.equal(elements.get('legality-audit').hidden,true);
  assert.equal(elements.get('recall-chart').children[0].tag,'svg');
});

test('source dashboard shows recorded source loss, illegal source percentage, and precise legal-list accuracy',()=>{
  const {render,elements}=dashboard();
  const progress={architecture:'legal-list-source32',status:'training',positions_trained:256,
    train_loss:.556,source_loss:.55,source_legality_loss:.005,legal_list_loss:.001,
    legal_list:{precision:1,recall:1,exact_match:.999999},source:{accuracy:.42,illegal_rate:.001}};
  render({progress,config:{architecture:'legal-list-source32'}});
  assert.equal(elements.get('loss-chart-title').textContent,'Recorded-source loss');
  assert.equal(elements.get('accuracy').textContent,'99.9999%');
  assert.equal(elements.get('source-accuracy').textContent,'42.0%');
  assert.equal(elements.get('source-illegal').textContent,'0.1%');
  assert.equal(elements.get('source-illegal-chart').children[0].tag,'svg');
  assert.match(elements.get('source-illegal-chart').children[0].attributes['aria-label'],/^Percentage of illegal source choices/);
  render({progress,config:{architecture:'legal-list-source32',source_loss_weights:{recorded_source:0}}});
  assert.equal(elements.get('loss-chart-title').textContent,'Legality loss');
  assert.equal(elements.get('source-accuracy-card').hidden,true);
  assert.equal(elements.get('source-accuracy-chart-card').hidden,true);
  assert.equal(elements.get('source-illegal-card').hidden,false);
});

test('mixed destination dashboard shows conditional accuracy and legality separately',()=>{
  const {render,elements}=dashboard();
  const progress={architecture:'legal-list-destination32',status:'training',positions_trained:256,train_loss:.55,
    destination:{source_match_rate:.5,accuracy:.75,side_accuracy:.8,illegal_rate:.025,side_illegal_rate:.01,eligible_positions:250}};
  render({progress,config:{architecture:'legal-list-destination32',destination_objective:'mixed'}});
  assert.equal(elements.get('loss-chart-title').textContent,'Combined destination loss');
  assert.equal(elements.get('destination-accuracy').textContent,'75.0%');
  assert.equal(elements.get('destination-source-match').textContent,'50.0% of sources matched your choice');
  assert.equal(elements.get('destination-illegal').textContent,'2.5%');
  assert.equal(elements.get('destination-accuracy-chart').children[0].tag,'svg');
  render({progress,config:{architecture:'legal-list-destination32',destination_objective:'mixed',
    destination_loss_weights:{recorded:.01,legality:1}}});
  assert.equal(elements.get('loss-detail').textContent,'0.01× recorded destination · 1× legality');
});

test('standalone destination dashboard counts supplied labels without a source decoder',()=>{
  const {render,elements}=dashboard();
  render({progress:{architecture:'destination-resnet32',status:'training',positions_trained:256,train_loss:.5,
    destination:{labelled_positions:256,accuracy:.7,illegal_rate:.02,side_illegal_rate:.03}},
    config:{architecture:'destination-resnet32',destination_objective:'mixed'}});
  assert.equal(elements.get('destination-source-match').textContent,'256 recorded destinations');
  assert.equal(elements.get('destination-accuracy').textContent,'70.0%');
  assert.equal(elements.get('accuracy-card').hidden,true);
  assert.equal(elements.get('source-illegal-card').hidden,true);
  assert.match(elements.get('architecture').textContent,/8 blocks.*helper at block 3/);
});

test('Stockfish audit dashboard shows raw illegality over all unique positions',()=>{
  const {render,elements}=dashboard();
  render({config:{architecture:'stockfish-source-audit',engine:'Stockfish 16',depth:2,workers:2},
    progress:{status:'collecting',positions:400,checked:410,baseline_illegal:20,baseline_side_illegal:12,games:4}});
  assert.equal(elements.get('status').textContent,'Collecting');
  assert.equal(elements.get('loss').textContent,'5%');
  assert.equal(elements.get('accuracy').textContent,'3%');
  assert.equal(elements.get('positions').textContent,'400');
  assert.equal(elements.get('loss-chart').children[0].tag,'svg');
});
