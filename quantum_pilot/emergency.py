"""Emergency last-burn scheduling in actual LunarLander-v3 physics.

First falsifier: do the two fixed, equal-fuel burn schedules ever have different
landing outcomes in both directions? If not, an always-select-one classifier
would dominate and there is no reason to train a quantum decision model.
"""
import argparse
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from scipy.optimize import differential_evolution

from .sensor_search import data,ghz_states,action_probabilities,episode_difference

ROOT=Path('results_sensor/emergency')


def observation(env):
    w=env.unwrapped
    body=w.lander
    return np.asarray([(body.position.x-10)/10,
        (body.position.y-(w.helipad_y+.6))/(400/30/2),
        body.linearVelocity.x*10/50,body.linearVelocity.y*(400/30/2)/50,
        body.angle,20*body.angularVelocity/50,
        float(w.legs[0].ground_contact),float(w.legs[1].ground_contact)],dtype=np.float64)


def reset_to_state(env,state,seed=7000):
    """Move the complete articulated vehicle, preserving leg/joint geometry."""
    env.reset(seed=int(seed))
    # Settle the spring-loaded joints in free flight before relocating them.
    for _ in range(20):env.step(0)
    w=env.unwrapped
    old=np.array(w.lander.position)
    delta=float(state[4]-w.lander.angle)
    rotation=np.array([[np.cos(delta),-np.sin(delta)],[np.sin(delta),np.cos(delta)]])
    pos=np.array([10+10*state[0],w.helipad_y+.6+(400/30/2)*state[1]])
    velocity=np.array([state[2]*5,state[3]*7.5])
    omega=float(state[5]*2.5)
    for body in [w.lander]+w.legs:
        offset=rotation@(np.array(body.position)-old)
        body.position=tuple(pos+offset)
        body.angle+=delta
        body.angularVelocity=omega
        body.linearVelocity=tuple(velocity+omega*np.array([-offset[1],offset[0]]))
        body.awake=True
    for leg in w.legs:leg.ground_contact=False
    w.world.ClearForces()
    w.game_over=False
    w.prev_shaping=None
    env._elapsed_steps=0
    actual=observation(env)
    if not np.allclose(actual[:6],np.asarray(state)[:6],atol=2e-6):
        raise ValueError(f'Reset mismatch: {actual} vs {state}')
    return actual


def lateral_action(state,burn):
    correction=.5*(np.clip(.5*state[0]+state[2],-.4,.4)-state[4])-state[5]
    if abs(correction)>.15 or (not burn and abs(correction)>.05):return 1 if correction>0 else 3
    return 2 if burn else 0


def simulate(state,schedule,seed=7000,burn_frames=8,delay=6,horizon=300):
    env=gym.make('LunarLander-v3')
    obs=reset_to_state(env,state,seed)
    reward_sum=0.;burns=0;max_height=float(obs[1])
    for t in range(horizon):
        begin=0 if schedule==0 else delay
        burn=begin<=t<begin+burn_frames
        action=lateral_action(obs,burn)
        if obs[6] and obs[7]:action=0
        burns+=action==2
        obs,reward,terminated,truncated,_=env.step(action)
        reward_sum+=float(reward);max_height=max(max_height,float(obs[1]))
        if terminated or truncated:break
    else:terminated=False;truncated=True
    env.close()
    return {'landed':bool(terminated and reward==100),'outcome':'landed' if terminated and reward==100 else ('failure' if terminated else 'timeout'),
            'reward':reward_sum,'steps':t+1,'main_engine_fires':burns,'final_state':obs.tolist(),'max_height':max_height}


def mechanical_screen():
    ROOT.mkdir(parents=True,exist_ok=True)
    config={'burn_frames':8,'delay_frames':6,'horizon_frames':300,
        'control':'One selection between early and delayed equal-budget final burns, followed by no more main-engine fuel',
        'lateral':'Identical lateral stabilizer for both schedules',
        'grid':'Predeclared mechanistic screen, synthetic states; no ML training or quantum comparison'}
    (ROOT/'mechanical_protocol.json').write_text(json.dumps(config,indent=2))
    rows=[]
    for h in [.005,.02,.05,.10]:
        for v in [-.02,-.06,-.12,-.20]:
            state=np.array([0,h,0,v,0,0,0,0],dtype=float)
            outcomes=[simulate(state,a) for a in [0,1]]
            rows.append({'height':h,'vertical_velocity':v,'outcomes':outcomes})
    counts={'early_only':sum(r['outcomes'][0]['landed'] and not r['outcomes'][1]['landed'] for r in rows),
            'late_only':sum(r['outcomes'][1]['landed'] and not r['outcomes'][0]['landed'] for r in rows),
            'both':sum(r['outcomes'][0]['landed'] and r['outcomes'][1]['landed'] for r in rows),
            'neither':sum(not r['outcomes'][0]['landed'] and not r['outcomes'][1]['landed'] for r in rows)}
    result={'config':config,'counts':counts,'rows':rows}
    (ROOT/'mechanical_screen.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'counts':counts,'outcomes':[(r['height'],r['vertical_velocity'],[a['outcome'] for a in r['outcomes']]) for r in rows]},indent=2))


def sample_cases(d,pool,count,seed):
    """Balance physical starting ranges, never labels or observed model wins."""
    rng=np.random.default_rng(seed);x=d['x']
    groups=[]
    for lo,hi in zip([.005,.03,.06],[.03,.06,.10]):
        for vlo,vhi in zip([-.24,-.16,-.10],[-.16,-.10,-.02]):
            candidates=pool[(x[pool,1]>=lo)&(x[pool,1]<hi)&(x[pool,3]>=vlo)&(x[pool,3]<vhi)]
            if len(candidates):groups.append(rng.permutation(candidates))
    chosen=[]
    if not groups:raise ValueError('No eligible starting states')
    while len(chosen)<count:
        for g in groups:
            if len(chosen)>=count:break
            # Replacement at dataset level is disallowed; states from repeated
            # source episodes are grouped in the uncertainty calculation.
            remaining=g[~np.isin(g,chosen)]
            if len(remaining):chosen.append(int(remaining[0]))
        if len(chosen)>=sum(len(g) for g in groups):break
    return np.asarray(chosen),rng.integers(10000,1000000,size=len(chosen))


def generate_cases(d,indices,seeds):
    # Same flights as before, reusing one environment per worker and running cases in parallel.
    from .emergency_fast import generate_cases_fast
    return generate_cases_fast(d['x'],indices,seeds)


def success_measurement(states,success):
    # Optimize expected completed-mission success. Equal-success states are
    # retained and contribute no preference, rather than being cherry-picked.
    delta=np.einsum('b,bi,bj->ij',success[:,0].astype(float)-success[:,1],states,states.conj())/len(states)
    val,vec=np.linalg.eigh((delta+delta.conj().T)/2)
    early=(vec*(val>0))@vec.conj().T
    return np.stack([early,np.eye(len(early))-early])


def success_scores(probabilities,success):
    return np.sum(probabilities*success,axis=1)


def count_weights(probabilities):
    result=np.array([1.])
    for p in probabilities:result=np.convolve(result,[1-p,p])
    return result


def phase_basis(angles,copies=4):
    k=np.arange(copies+1)
    a=np.exp(1j*angles[:,0,None]*k)
    b=np.exp(1j*angles[:,1,None]*k)
    return (a[:,:,None]*b[:,None,:]).reshape(len(angles),-1)


def product_with_preparation(angles,prep,copies=4):
    a=count_weights(prep[:copies]);b=count_weights(prep[copies:])
    return phase_basis(angles,copies)*np.sqrt(np.outer(a,b).reshape(-1))[None,:]


def optimize_product_preparation(angles,success,copies=4,seed=78):
    """Optimize every independent pure probe's population, plus exact readout.

    Arbitrary fixed input phases commute with the sensed phases and can be
    removed by the unrestricted joint decoder. Sensor populations therefore
    parameterize the full pure product-preparation family for this phase model.
    No claim of a rigorous global optimization certificate is made for DE.
    """
    basis=phase_basis(angles,copies)
    difference=success[:,0].astype(float)-success[:,1]
    kernel=np.einsum('b,bi,bj->ij',difference,basis,basis.conj())/len(angles)
    base=float(success[:,1].mean())
    def loss(prep):
        p=np.outer(count_weights(prep[:copies]),count_weights(prep[copies:])).reshape(-1)
        root=np.sqrt(p)
        delta=root[:,None]*kernel*root[None,:]
        eigen=np.linalg.eigvalsh((delta+delta.conj().T)/2)
        return -(base+np.maximum(eigen,0).sum())
    start=time.perf_counter()
    equal=np.full(2*copies,.5)
    optimized=differential_evolution(loss,[(.001,.999)]*(2*copies),seed=seed,
          x0=equal,maxiter=65,popsize=7,tol=1e-7,polish=True,workers=1)
    prep=optimized.x if optimized.fun<loss(equal) else equal
    state=product_with_preparation(angles,prep,copies)
    effects=success_measurement(state,success)
    return prep,effects,{'seconds':time.perf_counter()-start,'evaluations':optimized.nfev,
        'equal_probe_train_success':-float(loss(equal)),'optimized_train_success':-float(loss(prep)),
        'populations':prep.tolist(),'termination':str(optimized.message),
        'scope':'Full pure-product probe populations, numerically optimized; globally optimal measurement for every evaluated preparation'}


def train_screen(ntrain=128,nval=64):
    ROOT.mkdir(parents=True,exist_ok=True)
    # Fixed scenario and encoder before collecting new outcome labels.
    protocol={'train_cases':ntrain,'screen_cases':nval,'burn_frames':8,'delay_frames':6,
        'height_bins':[.005,.03,.06,.10],'descent_rate_bins':[-.24,-.16,-.10,-.02],
        'source':'Public LunarLander-v2 heights and vertical velocities, disjoint source episodes',
        'initial_condition':'Stabilized vertical approach (other kinematic coordinates zero)',
        'sensor':'Eight phase probes, four each for height and descent; one simultaneous exposure',
        'encoder':'0.4*atan(z), normalization fitted on training cases only',
        'mission':'Computer cold-start immediately before an irrevocable selection between two equal-budget last-burn programs',
        'fairness':'Both know the starting prior. No earlier telemetry exists in this episode; no controller history is erased.',
        'control':'Common lateral stabilization and contact handling; no additional vertical commands after the chosen program',
        'labels':'Counterfactual safe-landing outcomes in LunarLander-v3; generated supervised targets, not original PPO labels',
        'comparator':'Optimized independent probe preparations AND unrestricted globally optimal quantum readout; stronger than conventional local sensing plus classical ML'}
    (ROOT/'training_protocol.json').write_text(json.dumps(protocol,indent=2))
    d=data()
    train,seeds=sample_cases(d,d['fit_pool'],ntrain,771)
    val,vseeds=sample_cases(d,d['screen_pool'],nval,772)
    print('Generating training counterfactuals',len(train)*2,flush=True)
    x,y,traces=generate_cases(d,train,seeds)
    print('Generating screening counterfactuals',len(val)*2,flush=True)
    xv,yv,vtraces=generate_cases(d,val,vseeds)
    mean=x[:,[1,3]].mean(0);std=np.maximum(x[:,[1,3]].std(0),1e-6)
    phi=.4*np.arctan((x[:,[1,3]]-mean)/std)
    phiv=.4*np.arctan((xv[:,[1,3]]-mean)/std)
    qe=success_measurement(ghz_states(phi,4),y)
    print('Optimizing strongest independent-probe comparator',flush=True)
    prep,pe,optimization=optimize_product_preparation(phi,y)
    qs=success_scores(action_probabilities(ghz_states(phiv,4),qe),yv)
    ps=success_scores(action_probabilities(product_with_preparation(phiv,prep),pe),yv)
    oracle=np.max(yv,axis=1).astype(float)
    result={'protocol':protocol,'source_train_rows':train.tolist(),'source_screen_rows':val.tolist(),
        'train_outcome_counts':{'early_only':int(np.sum(y[:,0]&~y[:,1])),'late_only':int(np.sum(y[:,1]&~y[:,0])),
             'both':int(np.sum(y[:,0]&y[:,1])),'neither':int(np.sum(~y[:,0]&~y[:,1]))},
        'screen_outcome_counts':{'early_only':int(np.sum(yv[:,0]&~yv[:,1])),'late_only':int(np.sum(yv[:,1]&~yv[:,0])),
             'both':int(np.sum(yv[:,0]&yv[:,1])),'neither':int(np.sum(~yv[:,0]&~yv[:,1]))},
        'quantum_expected_landing_rate':float(qs.mean()),'classical_ceiling_expected_landing_rate':float(ps.mean()),
        'always_early_landing_rate':float(yv[:,0].mean()),'always_late_landing_rate':float(yv[:,1].mean()),
        'perfect_observation_landing_ceiling':float(oracle.mean()),
        'comparison':episode_difference(qs,ps,d['episodes'][val]),'product_optimizer':optimization}
    (ROOT/'screen.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(ROOT/'models.npz',quantum_effects=qe,product_effects=pe,product_preparation=prep,
        mean=mean,std=std,strength=.4,copies=4,source_train=train,source_screen=val)
    np.savez_compressed(ROOT/'dataset_screen.npz',train_states=x,train_success=y,train_seeds=seeds,
        screen_states=xv,screen_success=yv,screen_seeds=vseeds)
    (ROOT/'counterfactual_traces.json').write_text(json.dumps({'train':traces,'screen':vtraces}))
    print(json.dumps(result,indent=2),flush=True)


def confirm(n=256):
    """One frozen confirmation; no further sample-size extension on failure."""
    m=np.load(ROOT/'models.npz');d=data()
    protocol={'cases':n,'seed':773,'source':'Reserved confirmation source episodes',
        'models':'Frozen models.npz from 128 training cases; no refitting',
        'primary':'Difference in expected mission landing probability, episode-cluster bootstrap 95% CI',
        'stopping':'One confirmation only; reject significant-advantage claim if interval contains zero',
        'measurement':'Exact Born expectation over one simultaneous sensing window; no probabilities supplied to controller'}
    (ROOT/'confirmation_protocol.json').write_text(json.dumps(protocol,indent=2))
    idx,seeds=sample_cases(d,d['confirm'],n,773)
    print('Generating frozen confirmation counterfactuals',len(idx)*2,flush=True)
    x,y,traces=generate_cases(d,idx,seeds)
    phi=float(m['strength'])*np.arctan((x[:,[1,3]]-m['mean'])/m['std'])
    qp=action_probabilities(ghz_states(phi,4),m['quantum_effects'])
    pp=action_probabilities(product_with_preparation(phi,m['product_preparation']),m['product_effects'])
    qs=success_scores(qp,y);ps=success_scores(pp,y)
    comparison=episode_difference(qs,ps,d['episodes'][idx])
    comparison['note']='Expected mission landing probability; CI resamples source episodes, conditional on frozen training.'
    result={'protocol':protocol,'cases':len(idx),'source_episodes':len(np.unique(d['episodes'][idx])),
        'quantum_expected_landing_rate':float(qs.mean()),
        'optimized_independent_probe_expected_landing_rate':float(ps.mean()),
        'always_early_landing_rate':float(y[:,0].mean()),'always_late_landing_rate':float(y[:,1].mean()),
        'perfect_observation_landing_ceiling':float(y.max(axis=1).mean()),'comparison':comparison,
        'significant':bool(comparison['episode_bootstrap_ci95'][0]>0),
        'scope':'Numerically optimized pure-product preparation and exact joint measurement; no universal classical bound or quantum hardware claim'}
    np.savez_compressed(ROOT/'dataset_confirmation.npz',states=x,success=y,seeds=seeds,source_rows=idx,
        quantum_probabilities=qp,product_probabilities=pp,quantum_scores=qs,product_scores=ps)
    (ROOT/'confirmation_traces.json').write_text(json.dumps(traces))
    (ROOT/'confirmation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


def audit():
    from .sensor_search import binary_physical_probabilities,noisy_ghz_actions
    m=np.load(ROOT/'models.npz');v=np.load(ROOT/'dataset_confirmation.npz');d=data()
    phi=float(m['strength'])*np.arctan((v['states'][:,[1,3]]-m['mean'])/m['std'])
    y=v['success'];qs=v['quantum_scores'];ps=v['product_scores'];ep=d['episodes'][v['source_rows']]
    # Deliberately leak labels for a conservative diagnostic, never deployment.
    oracle=[]
    for seed in [78,79,80]:
        prep,effects,info=optimize_product_preparation(phi,y,seed=seed)
        scores=success_scores(action_probabilities(product_with_preparation(phi,prep),effects),y)
        oracle.append({'seed':seed,'landing_rate':float(scores.mean()),'optimization':info,
            'quantum_vs_test_label_oracle':episode_difference(qs,scores,ep)})
    qp=action_probabilities(ghz_states(phi[:8],4),m['quantum_effects'])
    physical=binary_physical_probabilities(phi[:8],m['quantum_effects'])
    noise={}
    for eta in [.999,.99,.98,.95,.9]:
        score=success_scores(noisy_ghz_actions(phi,m['quantum_effects'],4,eta),y)
        noise[str(eta)]={'expected_landing_rate':float(score.mean()),'comparison_to_ideal_product':episode_difference(score,ps,ep)}
    result={'physical_eight_qubit_max_probability_error':float(abs(qp-physical).max()),
        'test_label_oracles':oracle,'noise_visibility_per_probe':noise,
        'extra_time_control':'Four sequential phase interactions on one coherent probe per field reproduce the GHZ logical state; advantage vanishes if this extra exposure time is permitted.',
        'limitations':'Ideal phase-sensor model; finite-sample fixed-training intervals; no global preparation certificate, gate noise or demonstrated physical spacecraft sensor.'}
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['screen','train','confirm','audit'])
    p.add_argument('--root',default=str(ROOT),help='Output folder; use a new one to keep the frozen results')
    args=p.parse_args()
    ROOT=Path(args.root)
    if args.command=='screen':mechanical_screen()
    if args.command=='train':train_screen()
    if args.command=='confirm':confirm()
    if args.command=='audit':audit()
