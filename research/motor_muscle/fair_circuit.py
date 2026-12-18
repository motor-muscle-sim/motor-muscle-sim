"""Continuous-time behavioral circuit and one-joint mechanics benchmark.

Partitioning each antagonist into N parallel branches uses R_i=N*R,
L_i=N*L, Cth_i=Cth/N and H_i=H/N. j=N*i is the scaled branch
current; means therefore represent physical sums, not post-hoc energy scaling.
The RC neuron, motor RL circuits, heat and mechanical state share one ODE.
This is neither a trained LLM nor a transistor-level hardware model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def simulate(n=64, seeds=16, duration=2., dt=.001, bias=0., scenario='uniform', tau=.02,
             drive_scale=1.):
    if n % 2 or seeds < 1:
        raise ValueError('even branch count and positive seeds required')
    shape=(seeds,2,n)
    q=np.zeros(seeds); w=q.copy(); neuron=q.copy(); energy=q.copy()
    current=np.zeros(shape); temp=np.full(shape,24.)
    healthy=np.ones(shape)
    # Paired seed amplitudes are shared at every spatial resolution.
    rng=np.random.default_rng(42)
    amplitude=rng.uniform(.15,.25,seeds)
    if scenario=='thermal':
        temp[:,:,:n//2]=80.; temp[:,:,n//2:]=60.
    elif scenario=='thermal_mean':
        temp[:]=70.
    elif scenario=='failure':
        healthy[:,:,:n//4]=0.
    elif scenario!='uniform':
        raise ValueError(scenario)
    sign=np.array([1.,-1.])[None,:,None]
    tracking=np.zeros(seeds); peak=temp.max(axis=(1,2))
    def rhs(t,q,w,v,i,T):
        target=amplitude*np.sin(2*np.pi*.7*t)
        # Behavioral differential-pair neuron plus RC settling; no sample/hold.
        dv=(np.tanh(4*(target-q)-.5*w)-v)/tau
        command=np.stack((np.maximum(v,0),np.maximum(-v,0)),axis=1)[:,:,None]
        health=healthy*np.clip((95-T)/20,0,1)
        pref=np.clip((75-T)/20,-1,1)
        weights=health*np.exp(.35*bias*pref)
        voltage=np.clip(12*drive_scale*command*weights/np.maximum(weights.mean(axis=2,keepdims=True),1e-12)*health,0,12)
        resistance=2.1*(1+.0039*(T-24))
        # Unidirectional driver; clipping at zero current implements its diode.
        di=(voltage-resistance*i-.8*w[:,None,None]*sign)/.0252
        di=np.where((i<=0)&(di<0),0,di)*healthy
        torque=.8*(i*healthy*sign).mean(axis=2).sum(axis=1)
        dw=(torque-.2*w-2*q)/.08
        dT=(i*i*resistance-.42*(T-24))/20
        power=(voltage*i).mean(axis=2).sum(axis=1)
        return w,dw,dv,di,dT,power,target
    steps=round(duration/dt)
    for step in range(steps):
        t=step*dt
        a=rhs(t,q,w,neuron,current,temp)
        b=rhs(t+dt/2,q+dt/2*a[0],w+dt/2*a[1],neuron+dt/2*a[2],
              np.maximum(0,current+dt/2*a[3]),temp+dt/2*a[4])
        tracking+=dt*(q+dt/2*a[0]-b[6])**2
        q+=dt*b[0]; w+=dt*b[1]; neuron+=dt*b[2]
        current=np.maximum(0,current+dt*b[3]); temp+=dt*b[4]
        energy+=dt*b[5]
        peak=np.maximum(peak,temp.max(axis=(1,2)))
    return {'rmse_rad':np.sqrt(tracking/duration).tolist(),'energy_j':energy.tolist(),
            'peak_temperature_c':peak.tolist(),'final_angle_rad':q.tolist()}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True)
    args=p.parse_args()
    out={'scope':'continuous behavioral RC/RL/thermal/one-joint ODE; explicit midpoint integration',
         'seed':42,'seeds':16,'duration_s':2,'dt_s':.001,
         'budget_per_antagonist':{'voltage_v':12,'resistance_ohm':2.1,'inductance_h':.0252,
                                  'thermal_capacity_j_per_k':20,'cooling_w_per_k':.42,'torque_constant':.8},
         'cases':{}}
    for scenario in ('uniform','thermal','failure'):
        for n in (2,64,320,640):
            for bias in (0.,1.):
                key=f'{scenario}/n={n}/bias={bias:g}'
                # n=2 cannot represent 25% failure exactly; omit that comparison.
                if scenario=='failure' and n==2: continue
                out['cases'][key]=simulate(n=n,bias=bias,scenario=scenario)
    out['convergence']={str(dt):simulate(n=64,scenario='thermal',bias=1,dt=dt) for dt in (.0005,.00025)}
    out['mean_temperature_aggregate']=simulate(n=2,scenario='thermal_mean')
    out['rc_sweep']={str(tau):simulate(n=64,tau=tau) for tau in (.005,.02,.1,.5)}
    # Descriptive same-sample iso-energy comparison, not held-out optimization.
    target=np.mean(out['cases']['thermal/n=64/bias=0']['energy_j'])
    low,high=0.,1.
    for _ in range(12):
        scale=(low+high)/2
        matched=simulate(n=64,scenario='thermal',bias=1,drive_scale=scale)
        if np.mean(matched['energy_j'])>target: high=scale
        else: low=scale
    out['iso_energy']={'drive_scale':scale,'calibration':'same 16 paired amplitudes; descriptive only',
                      'result':matched,'target_mean_energy_j':target}
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
    for scenario in ('uniform','thermal','failure'):
        a=out['cases'][f'{scenario}/n=64/bias=0']; b=out['cases'][f'{scenario}/n=64/bias=1']
        delta=np.array(b['rmse_rad'])-a['rmse_rad']
        print(scenario,'paired RMSE delta',delta.mean(),'range',delta.min(),delta.max(),
              'energy delta',np.mean(np.array(b['energy_j'])-a['energy_j']))

if __name__=='__main__': main()
