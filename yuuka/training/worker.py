"""Explicit single-process training worker; importing this module starts no work."""
from pathlib import Path
from yuuka.runs import read_json, write_json, sha256
from yuuka.training.stopping import TrendStop


def prepare_snapshot(upstream_script, destination):
    """Instrument a new copy, never the upstream checkout or an existing run."""
    upstream_script, destination = Path(upstream_script).resolve(), Path(destination)
    text = upstream_script.read_text(encoding='utf8')
    for key in ['valid_interval', 'save_interval']:
        needle = 'step % '+key+' == 0'
        if text.count(needle) != 1:
            raise ValueError('Unexpected upstream trainer interval structure')
        text = text.replace(needle, '(step + 1) % '+key+' == 0')
    text = text.replace('project_root = Path(__file__).parent.parent',
                        'project_root = Path('+repr(str(upstream_script.parent.parent))+')')
    needle = '                save_checkpoint(model, optimizer, scheduler, save_dir, step, pretrained_path, hf_model_id, distribute)'
    if text.count(needle) != 1:
        raise ValueError('Unexpected upstream checkpoint structure')
    text = text.replace(needle, needle+'\n            if globals().get("EARLY_STOP_REQUESTED", False):\n                break')
    text = text.replace('save_checkpoint(model, optimizer, scheduler, save_dir, num_iters, pretrained_path, hf_model_id, distribute)',
                        'save_checkpoint(model, optimizer, scheduler, save_dir, step + 1, pretrained_path, hf_model_id, distribute)')
    text = text.replace('        train_ds = train_ds.select(keep_indices)',
                        '        assert len(keep_indices) == len(train_ds), "Unexpected dataset filtering"\n        train_ds = train_ds.select(keep_indices)')
    with destination.open('x', encoding='utf8') as target:
        target.write(text)

def run_training(run_dir):
    import collections,importlib.util,json,math,os,random
    import numpy as np
    import torch
    run=Path(run_dir).resolve();receipt=read_json(run/'run.json');config=receipt['config']
    assert receipt['explicit_execution_flag'] and config['num_iters']==config['max_steps']
    assert config['batch_size']==1 and config['num_workers']==0
    assert not (run/'metrics.jsonl').exists(), 'Worker refuses existing run metrics'
    assert not (run/'checkpoints/latest').exists(), 'Worker never resumes checkpoints'
    assert sha256(run/'trainer_snapshot.py')==receipt['trainer_snapshot_sha256']
    POLICY = receipt['early_stop_policy']
    assert config['num_iters']<=POLICY['maximum_updates']
    seed = receipt['seed'];accum = config['grad_accum_steps']

    torch.set_num_threads(6);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    spec=importlib.util.spec_from_file_location('maximum_official_trainer',run/'trainer_snapshot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from voxcpm.training.tracker import TrainingTracker
    from voxcpm.training.data import HFVoxCPMDataset
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    raw_log=TrainingTracker.log_metrics;raw_forward=VoxCPM2Model.forward;raw_validate=module.validate;raw_getitem=HFVoxCPMDataset.__getitem__
    micro=collections.deque(maxlen=accum);validation_capture=[];validating=False;trace_count=0;trend=TrendStop(POLICY);last_decision=None

    def getitem(self,idx):
        nonlocal trace_count
        item=raw_getitem(self,idx)
        if getattr(self, '_yuuka_training', False):
            assert len(self.dataset)==receipt['dataset']['train']['clips']
            with (run/'sample-trace.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'presentation':trace_count+1,'update':trace_count//accum+1,'micro':trace_count%accum,'manifest_index':int(idx)})+'\n')
            trace_count+=1
        return item
    HFVoxCPMDataset.__getitem__=getitem
    raw_build = module.build_dataloader
    loader_count = 0
    def build_loader(*args, **kwargs):
        nonlocal loader_count
        loader = raw_build(*args, **kwargs)
        loader.dataset._yuuka_training = loader_count == 0
        loader_count += 1
        return loader
    module.build_dataloader = build_loader


    def forward(self,*args,**kwargs):
        result=raw_forward(self,*args,**kwargs)
        if self.training:
            values={k:float(v.detach()) for k,v in result.items() if k.startswith('loss/')}
            assert all(math.isfinite(v) for v in values.values()),'Nonfinite micro-batch loss'
            micro.append(values)
        return result
    VoxCPM2Model.forward=forward

    def logged(self,metrics,split):
        metrics=dict(metrics);assert all(math.isfinite(v) for v in metrics.values() if isinstance(v,(float,int)))
        if validating and split=='val':validation_capture.append(metrics);return
        if split=='train':
            assert len(micro)==accum
            metrics.update({'mean/diff':float(np.mean([r['loss/diff'] for r in micro])),'mean/stop':float(np.mean([r['loss/stop'] for r in micro]))})
            metrics['mean/total']=metrics['mean/diff']+metrics['mean/stop']
            metrics['epoch_actual']=(self.step+1)*accum/receipt['dataset']['train']['clips']
        metrics['cuda_peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
        metrics['cuda_peak_reserved_gib']=torch.cuda.max_memory_reserved()/1024**3
        with (run/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'step':self.step,'update':self.step+1,'split':split,'metrics':metrics})+'\n')
        raw_log(self,metrics,split)
    TrainingTracker.log_metrics=logged

    def fixed_validate(*args,**kwargs):
        nonlocal validating,last_decision
        tracker=args[4];step=kwargs['step'];py_state=random.getstate();np_state=np.random.get_state()
        validation_capture.clear();validating=True
        try:
            for seed in POLICY['fixed_noise_seeds']:
                with torch.random.fork_rng(devices=[0]):
                    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    raw_validate(*args,**{**kwargs,'writer':None})
                    with (run/'validation-seeds.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'step':step,'update':step+1,'seed':seed,'metrics':validation_capture[-1]})+'\n')
            assert len(validation_capture)==3
        finally:validating=False;random.setstate(py_state);np.random.set_state(np_state)
        metrics={k:float(np.mean([r[k] for r in validation_capture])) for k in validation_capture[0]}
        metrics['noise_std/diff']=float(np.std([r['loss/diff'] for r in validation_capture],ddof=1))
        logged(tracker,metrics,'val')
        last_decision=trend.update(step+1,metrics)
        with (run/'early-stopping.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(last_decision)+'\n')
        module.EARLY_STOP_REQUESTED=last_decision['stop']
        print('TREND',json.dumps(last_decision),flush=True)
    module.validate=fixed_validate

    previous_cwd = Path.cwd()
    os.chdir(run)
    try:
        module.train(**config)
        assert trace_count%accum==0 and trace_count//accum<=config['num_iters']
        write_json(run/'completion.json',{'optimizer_updates':trace_count//accum,'clip_presentations':trace_count,
            'effective_epochs':trace_count/receipt['dataset']['train']['clips'],'early_stopped':bool(last_decision['stop']),
            'stop_reason':last_decision['reason'] if last_decision['stop'] else 'maximum_updates','last_trend':last_decision})
    finally:
        os.chdir(previous_cwd)
        HFVoxCPMDataset.__getitem__=raw_getitem
        VoxCPM2Model.forward=raw_forward
        TrainingTracker.log_metrics=raw_log
        write_json(run/'peak-vram.json',{'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
            'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3,'note':'PyTorch cumulative allocator peak, not total GPU usage.'})


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print('Preview only: worker requires --execute and a prepared execution receipt.')
        return
    run_training(args.run_dir)

if __name__=='__main__':
    main()
