"""Predeclared trend policy; never chooses checkpoints from test data."""
import math
POLICY={'minimum_updates':400,'validation_interval':50,'rolling_evaluations':3,
        'minimum_diffusion_improvement':0.002,'patience_evaluations':5,
        'total_deterioration_margin':0.05,'total_deterioration_patience':3,
        'maximum_updates':1200,'fixed_noise_seeds':[42,43,44]}

class TrendStop:
    def __init__(self, policy=None):
        self.policy = {**POLICY, **(policy or {})}
        self.history=[];self.best_diff=math.inf;self.best_total=math.inf;self.stale=0;self.worse_total=0
    def update(self,update,metrics):
        self.history.append(metrics)
        if len(self.history)<self.policy['rolling_evaluations']:return {'update':update,'stop':False,'reason':'collecting_three_validation_points'}
        diff=sum(r['loss/diff'] for r in self.history[-self.policy['rolling_evaluations']:])/self.policy['rolling_evaluations']
        total=sum(r['loss/total'] for r in self.history[-self.policy['rolling_evaluations']:])/self.policy['rolling_evaluations']
        improved=diff<self.best_diff-self.policy['minimum_diffusion_improvement']
        if improved:self.best_diff=diff;self.stale=0
        else:self.stale+=1
        self.worse_total=self.worse_total+1 if total>self.best_total+self.policy['total_deterioration_margin'] and not improved else 0
        self.best_total=min(self.best_total,total)
        stop=update>=self.policy['minimum_updates'] and (self.stale>=self.policy['patience_evaluations'] or self.worse_total>=self.policy['total_deterioration_patience'])
        return {'update':update,'rolling_diffusion':diff,'rolling_total':total,'best_significant_diffusion':self.best_diff,
                'stale_evaluations':self.stale,'consecutive_total_deterioration':self.worse_total,'stop':stop,
                'reason':'consistent_total_deterioration' if stop and self.worse_total>=self.policy['total_deterioration_patience'] else 'diffusion_trend_plateau' if stop else 'continue'}
