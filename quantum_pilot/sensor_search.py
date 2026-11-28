"""Small, exact falsification experiments for sensor-limited LunarLander.

No raw state or analytic probability is exposed to a deployed policy. Exact
probabilities are used to integrate one-shot test accuracy, not as observations.
The initial screen solves tiny supervised minimum-error POVMs before attempting
variational circuit training. Quantum advantages are conditional on the stated
sensor resources; these are proposed observation environments, not real hardware.
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import null_space

OUT=Path('results_sensor')


def write(name,value):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def data(ntrain=2048,nval=2048):
    d=np.load('data/prepared.npz')
    rng=np.random.default_rng(82301)
    ids=rng.permutation(np.unique(d['episodes'][d['train']]))
    groups=np.split(ids,[600,700])
    indices={k:np.flatnonzero(np.isin(d['episodes'],g)) for k,g in zip(['fit_pool','screen_pool','confirm'],groups)}
    indices['fit']=rng.choice(indices['fit_pool'],min(ntrain,len(indices['fit_pool'])),replace=False)
    indices['screen']=rng.choice(indices['screen_pool'],min(nval,len(indices['screen_pool'])),replace=False)
    mean=d['x'][indices['fit_pool'],:6].mean(0)
    std=np.maximum(d['x'][indices['fit_pool'],:6].std(0),1e-6)
    manifest={'seed':82301,'training_episodes':groups[0].tolist(),'screening_episodes':groups[1].tolist(),
              'confirmation_episodes':groups[2].tolist(),'fit_rows':indices['fit'].tolist(),
              'screen_rows':indices['screen'].tolist(),'mean':mean.tolist(),'std':std.tolist(),
              'note':'Uses only episodes in the original training split. Confirmation data are not scored during screening.'}
    write('split.json',manifest)
    return {**dict(d),**indices,'sensor_mean':mean,'sensor_std':std}


def features(d,idx,columns=(2,3,4),strength=1.):
    z=(d['x'][idx,:6]-d['sensor_mean'])/d['sensor_std']
    return strength*np.arctan(z[:,columns])


def product_states(angles):
    v=np.ones((len(angles),1),dtype=np.complex128)
    for a in angles.T:
        q=np.stack([np.cos(a/2),np.sin(a/2)],1)
        v=(v[:,:,None]*q[:,None,:]).reshape(len(angles),-1)
    return v


def ghz_states(angles,copies=3):
    # Each independent group of r parallel phase sensors senses the same field.
    # GHZ preparation gives an effective phase r*phi in its logical subspace.
    # This 2**k representation omits unreachable GHZ basis states, but resource
    # accounting counts all r*k physical sensing qubits.
    return product_states(copies*angles)


def repeated_product_states(angles,copies=3):
    """Exact symmetric-subspace compression, not a reduced sensor budget."""
    v=np.ones((len(angles),1),dtype=np.complex128)
    for a in angles.T:
        c,s=np.cos(a/2),np.sin(a/2)
        q=np.stack([math.comb(copies,k)**.5*c**(copies-k)*s**k for k in range(copies+1)],1)
        v=(v[:,:,None]*q[:,None,:]).reshape(len(angles),-1)
    return v


def ensembles(states,labels,balanced=False):
    return np.stack([np.einsum('bi,bj->ij',states[labels==a],states[labels==a].conj())/(4*max(1,np.sum(labels==a)) if balanced else len(labels)) for a in range(4)])


def repair_povm(effects):
    # Project solver roundoff to valid PSD effects and renormalize completeness.
    cleaned=[]
    for e in effects:
        val,vec=np.linalg.eigh((e+e.conj().T)/2)
        cleaned.append((vec*np.maximum(val,0))@vec.conj().T)
    total=sum(cleaned)
    val,vec=np.linalg.eigh(total)
    inv=(vec/np.sqrt(np.maximum(val,1e-14)))@vec.conj().T
    return np.stack([inv@e@inv for e in cleaned])


def optimal_povm(states,labels,balanced=False):
    import cvxpy as cp
    rho=ensembles(states,labels,balanced)
    dim=states.shape[1]
    # All inputs in these initial experiments are real, so a real symmetric
    # optimal POVM exists. This makes the convex screen substantially cheaper.
    effects=[cp.Variable((dim,dim),symmetric=True) for _ in range(4)]
    eq=sum(effects)==np.eye(dim)
    objective=cp.Maximize(sum(cp.trace(e@r.real) for e,r in zip(effects,rho)))
    problem=cp.Problem(objective,[eq]+[e>>0 for e in effects])
    start=time.perf_counter()
    if dim<=32:
        problem.solve(solver='CLARABEL',tol_gap_abs=1e-8,tol_feas=1e-8,tol_gap_rel=1e-8,max_iter=150)
    else:
        problem.solve(solver='SCS',eps=2e-6,max_iters=2500)
    if problem.status not in ['optimal','optimal_inaccurate']:
        raise RuntimeError(problem.status)
    povm=repair_povm(np.stack([e.value for e in effects]))
    dual=np.asarray(eq.dual_value)
    # CVXPY may return a triangular multiplier for an equality whose variable
    # is symmetric. Only its symmetric part acts on symmetric POVM effects.
    dual=(dual+dual.T)/2
    # Shift dual to verified feasibility; trace gives a valid training upper
    # bound for this fixed state preparation even with solver roundoff.
    bounds=[]
    for sign in [1,-1]:
        cand=sign*dual
        shift=max(0.,max(-np.linalg.eigvalsh(cand-r.real).min() for r in rho))+1e-10
        bounds.append(float(np.trace(cand+shift*np.eye(dim))))
    upper=min(bounds)
    lower=float(np.einsum('aij,aji->',rho,povm).real)
    return povm,{'solver':problem.status,'seconds':time.perf_counter()-start,
                 'objective':'balanced_accuracy' if balanced else 'accuracy',
                 'train_lower':lower,'train_upper':upper,'duality_gap':upper-lower}


def action_probabilities(states,effects):
    return np.maximum(0.,np.einsum('bi,aij,bj->ba',states.conj(),effects,states).real)


def correct_probability(states,labels,effects):
    return action_probabilities(states,effects)[np.arange(len(labels)),labels]


def povm_unitary(effects):
    """Naimark dilation: two readout ancillas implement a four-action POVM."""
    roots=[]
    for effect in effects:
        val,vec=np.linalg.eigh(effect)
        roots.append((vec*np.sqrt(np.maximum(val,0)))@vec.conj().T)
    v=np.concatenate(roots,axis=0)
    u=np.concatenate([v,null_space(v.conj().T)],axis=1)
    if not np.allclose(u.conj().T@u,np.eye(len(u)),atol=1e-8):
        raise ValueError('Invalid POVM dilation')
    return u


def physical_ghz_probabilities(angles,effects,copies=4):
    import pennylane as qml
    unitary=povm_unitary(effects)
    n=copies*angles.shape[1]
    if n+2>10: raise ValueError('Competition qubit limit exceeded')
    dev=qml.device('default.qubit',wires=n+2)
    @qml.qnode(dev)
    def circuit(row):
        for j,phase in enumerate(row):
            first=j*copies
            qml.Hadamard(first)
            for k in range(1,copies):qml.CNOT([first,first+k])
            for k in range(copies):qml.RZ(phase,first+k)
            for k in range(copies-1,0,-1):qml.CNOT([first,first+k])
            qml.Hadamard(first);qml.S(first)
        qml.QubitUnitary(unitary,wires=[n,n+1]+[j*copies for j in range(angles.shape[1])])
        return qml.probs(wires=[n,n+1])
    return np.asarray([circuit(a) for a in angles])


def episode_difference(a,b,episode_ids):
    rng=np.random.default_rng(9937)
    delta=np.asarray(a)-np.asarray(b)
    ids=np.unique(episode_ids)
    totals=np.array([delta[episode_ids==e].sum() for e in ids])
    counts=np.array([(episode_ids==e).sum() for e in ids])
    draws=rng.integers(len(ids),size=(2000,len(ids)))
    boot=totals[draws].sum(1)/counts[draws].sum(1)
    return {'difference':float(delta.mean()),'episode_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),
            'episodes':len(ids),'note':'Exact expected one-copy accuracy; CI resamples complete episodes, conditional on training.'}


class AdaptiveLocal(torch.nn.Module):
    """Optimized local projective measurements with classical feed-forward.

    The basis of each measurement can depend on all preceding outcomes. All
    measurement orders are considered during screening. An unrestricted lookup
    table is the Bayes-optimal classical decoder for its discrete outcomes.
    """
    def __init__(self,n,seed=1):
        super().__init__()
        torch.manual_seed(seed)
        self.n=n
        self.axes=torch.nn.Parameter(torch.randn(2**n-1)*2)
        self.register_buffer('bits',((torch.arange(2**n)[:,None]>>torch.arange(n-1,-1,-1))&1))

    def forward(self,angles):
        p=torch.ones(len(angles),2**self.n,dtype=angles.dtype,device=angles.device)
        for j in range(self.n):
            prefix=(self.bits[:,:j]*(2**torch.arange(j-1,-1,-1,device=angles.device))).sum(1) if j else torch.zeros(2**self.n,dtype=torch.long,device=angles.device)
            basis=self.axes[2**j-1+prefix]
            expectation=torch.cos(angles[:,j,None]-basis[None,:])
            p=p*(1+(1-2*self.bits[:,j])[None,:]*expectation)/2
        return p


def train_local(angles,labels,steps=180,restarts=2):
    torch.set_num_threads(2)
    x=torch.as_tensor(angles,dtype=torch.float64)
    y=torch.as_tensor(np.eye(4)[labels],dtype=torch.float64)
    best=None
    start=time.perf_counter()
    for order in itertools.permutations(range(x.shape[1])):
        for seed in range(restarts):
            model=AdaptiveLocal(x.shape[1],seed+71).double()
            optimizer=torch.optim.Adam(model.parameters(),lr=.045)
            for step in range(steps):
                optimizer.zero_grad()
                p=model(x[:,order])
                joint=y.T@p/len(x)
                posterior=joint/(joint.sum(0,keepdim=True)+1e-15)
                if step < steps//2:
                    loss=-(joint*(posterior+1e-12).log()).sum()
                else:
                    loss=-joint.max(0).values.sum()
                loss.backward();optimizer.step()
            with torch.no_grad():
                joint=y.T@model(x[:,order])/len(x)
                score=float(joint.max(0).values.sum())
                if best is None or score>best['train_accuracy']:
                    best={'order':order,'axes':model.axes.detach().numpy().copy(),
                          'lookup':joint.argmax(0).numpy(),'train_accuracy':score}
    best['seconds']=time.perf_counter()-start
    return best


def local_correct(angles,labels,record):
    model=AdaptiveLocal(angles.shape[1]).double()
    with torch.no_grad():
        model.axes.copy_(torch.as_tensor(record['axes']))
        p=model(torch.as_tensor(angles[:,record['order']],dtype=torch.float64)).numpy()
    return (p*(record['lookup'][None,:]==labels[:,None])).sum(1)


def initial_screen():
    d=data()
    train,val=d['fit'],d['screen']
    y,yv=d['y'][train],d['y'][val]
    # One setting, chosen before outcomes: three critical flight quantities,
    # one sensor copy each. Stop here if local sensing matches joint sensing.
    args={'columns':[2,3,4],'strength':.7,'training_rows':len(train),'screen_rows':len(val),
          'sensor':'Three independent pure sensor qubits, RY(0.7*atan(z_i))|0>, one copy per decision',
          'controls':'Optimized adaptive local projective measurement; optimal classical lookup decoder; all 6 measurement orders and 2 initializations',
          'selection':'Measurement parameters and decoder fit on training rows only. Screening data used for early falsification, never confirmation.'}
    x=features(d,train,strength=.7);xv=features(d,val,strength=.7)
    effect,cert=optimal_povm(product_states(x),y)
    classical=train_local(x,y)
    qa=correct_probability(product_states(xv),yv,effect)
    ca=local_correct(xv,yv,classical)
    result={'config':args,'quantum_train_certificate':cert,'quantum_screen_accuracy':float(qa.mean()),
            'classical_screen_accuracy':float(ca.mean()),'classical_train_accuracy':classical['train_accuracy'],
            'comparison':episode_difference(qa,ca,d['episodes'][val]),'classical_seconds':classical['seconds']}
    np.savez_compressed(OUT/'screen_independent_models.npz',effects=effect,**{k:np.asarray(v) for k,v in classical.items()})
    write('screen_independent.json',result)
    print(json.dumps(result,indent=2),flush=True)


def parallel_screen(strength=.4,copies=3):
    d=data()
    train,val=d['fit'],d['screen']
    columns=(3,4)  # Vertical velocity and attitude: physical variables, no labels.
    x=features(d,train,columns,strength);xv=features(d,val,columns,strength)
    y,yv=d['y'][train],d['y'][val]
    q_train=ghz_states(x,copies);q_val=ghz_states(xv,copies)
    p_train=repeated_product_states(x,copies);p_val=repeated_product_states(xv,copies)
    q_effect,qcert=optimal_povm(q_train,y)
    p_effect,pcert=optimal_povm(p_train,y)
    qa=correct_probability(q_val,yv,q_effect)
    pa=correct_probability(p_val,yv,p_effect)
    # This deliberately overpowered conventional-probe control optimizes its
    # decoder using the screening labels. It is an empirical ceiling, not an
    # ordinary held-out ML model or an achievable classical-only measurement.
    _,ceiling=optimal_povm(p_val,yv)
    result={'config':{'columns':columns,'strength':strength,'copies_per_signal':copies,
              'sensing_qubits':len(columns)*copies,'readout_ancillas_max':2,
              'deadline':'One simultaneous exposure per probe; repeated sequential exposures would exceed the time budget',
              'signals':'vertical velocity and attitude, standardized on training episodes, phase=strength*atan(z)',
              'quantum_preparation':'GHZ within each equal-signal sensor group',
              'conventional_preparation':'Independent equatorial probes, same sensor count and interaction strength',
              'physical_status':'Proposed ideal sensing model, not existing LunarLander observations or flight hardware'},
            'quantum_train_certificate':qcert,'product_train_certificate':pcert,
            'quantum_screen_accuracy':float(qa.mean()),'product_joint_screen_accuracy':float(pa.mean()),
            'product_screen_oracle_upper':ceiling['train_upper'],
            'gap_above_product_screen_oracle':float(qa.mean()-ceiling['train_upper']),
            'comparison':episode_difference(qa,pa,d['episodes'][val]),
            'warning':'Product joint decoder permits entangling readout and is stronger than the classical readout class for this specified probe preparation. No bound over arbitrary product-state preparations or repeated observations is claimed.'}
    tag=f'parallel_r{copies}_s{strength:g}'
    write(tag+'.json',result)
    np.savez_compressed(OUT/(tag+'.npz'),quantum_effects=q_effect,product_effects=p_effect,
                        columns=columns,strength=strength,copies=copies)
    print(json.dumps(result,indent=2),flush=True)


def count_probabilities(angles,axes,copies=4):
    angles=torch.as_tensor(angles,dtype=torch.float64)
    k=torch.arange(copies+1,dtype=torch.float64)
    comb=torch.as_tensor([math.comb(copies,int(i)) for i in k],dtype=torch.float64)
    plus=((1+torch.cos(angles-axes))/2).clamp(1e-12,1-1e-12)
    p=comb*plus[:,:,None]**k*(1-plus[:,:,None])**(copies-k)
    return (p[:,0,:,None]*p[:,1,None,:]).reshape(len(angles),-1)


def fit_ramsey(angles,labels,copies=4):
    torch.set_num_threads(2)
    y=torch.as_tensor(np.eye(4)[labels],dtype=torch.float64)
    best=None
    for initial in [[np.pi/2,np.pi/2],[np.pi/3,2*np.pi/3]]:
        axes=torch.nn.Parameter(torch.as_tensor(initial,dtype=torch.float64))
        optimizer=torch.optim.Adam([axes],lr=.025)
        for step in range(180):
            optimizer.zero_grad()
            p=count_probabilities(angles,axes,copies)
            joint=y.T@p/len(y)
            posterior=joint/(joint.sum(0,keepdim=True)+1e-15)
            loss=-(joint*(posterior+1e-12).log()).sum()
            loss.backward()
            with torch.no_grad():
                score=float(joint.max(0).values.sum())
                if best is None or score>best['train_accuracy']:
                    best={'axes':axes.detach().numpy().copy(),'lookup':joint.argmax(0).numpy(),
                          'train_accuracy':score}
            optimizer.step()
    return best


def ramsey_actions(angles,model,copies=4):
    p=count_probabilities(angles,torch.as_tensor(model['axes']),copies).detach().numpy()
    return p@np.eye(4)[model['lookup']]


def noisy_ghz_actions(angles,effects,copies,visibility):
    # Worst-case robustness control: attenuate only the entangled probe's
    # coherence, while the product-probe comparator remains ideal.
    rho=np.ones((len(angles),1,1),dtype=np.complex128)
    v=visibility**copies
    for a in angles.T:
        psi=product_states((copies*a)[:,None])
        local=v*np.einsum('bi,bj->bij',psi,psi.conj())+(1-v)*np.eye(2)[None]/2
        rho=np.einsum('bij,bkl->bikjl',rho,local).reshape(len(angles),rho.shape[1]*2,rho.shape[2]*2)
    return np.einsum('bij,aji->ba',rho,effects).real


def measured_metrics(probabilities,labels,episodes,seed=861):
    correct=probabilities[np.arange(len(labels)),labels]
    rng=np.random.default_rng(seed)
    sampled=(rng.random(len(labels))[:,None]>np.cumsum(probabilities,axis=1)[:,:-1]).sum(1)
    cm=np.array([probabilities[labels==a].sum(0) for a in range(4)])
    recall=np.diag(cm)/np.maximum(cm.sum(1),1e-15)
    precision=np.diag(cm)/np.maximum(cm.sum(0),1e-15)
    return {'expected_accuracy':float(correct.mean()),'single_copy_sampled_accuracy':float(np.mean(sampled==labels)),
            'expected_confusion':cm.tolist(),'expected_macro_f1':float(np.mean(2*precision*recall/np.maximum(precision+recall,1e-15))),
            'episodes':len(np.unique(episodes))},correct


def confirm():
    # Freeze the candidate before opening the new confirmation episode bank.
    candidate={'tag':'parallel_r4_s0.4','copies':4,'strength':.4,'columns':[3,4],
               'selection':'Best screening gap among r3/s.4, r4/s.4, r4/s.6; independent-single-copy screen rejected',
               'confirmation':'All rows in the reserved 100 episodes; no further model selection on these results',
               'primary_metric':'Expected action accuracy; paired bootstrap by full episode',
               'minimum_screen_effect':.02}
    write('frozen_candidate.json',candidate)
    d=data();train,val=d['fit'],d['confirm']
    fit=features(d,train,(3,4),.4);x=features(d,val,(3,4),.4)
    y,yv=d['y'][train],d['y'][val];ep=d['episodes'][val]
    saved=np.load(OUT/'parallel_r4_s0.4.npz')
    qe,pe=saved['quantum_effects'],saved['product_effects']
    ramsey=fit_ramsey(fit,y)
    qp=action_probabilities(ghz_states(x,4),qe)
    pp=action_probabilities(repeated_product_states(x,4),pe)
    cp=ramsey_actions(x,ramsey,4)
    qm,qa=measured_metrics(qp,yv,ep)
    pm,pa=measured_metrics(pp,yv,ep)
    cm,ca=measured_metrics(cp,yv,ep)
    # Product decoder oracle is intentionally fitted with confirmation labels:
    # it is a conservative empirical ceiling, NOT a held-out trained baseline.
    _,product_oracle=optimal_povm(repeated_product_states(x,4),yv)
    robustness={}
    for visibility in [.99,.95,.9]:
        p=noisy_ghz_actions(x,qe,4,visibility)
        score=p[np.arange(len(yv)),yv]
        robustness[str(visibility)]={'expected_accuracy':float(score.mean()),
            'versus_ideal_product':episode_difference(score,pa,ep)}
    result={'candidate':candidate,'confirmation_rows':len(val),'quantum':qm,'product_joint_decoder':pm,
            'classical_ramsey_bayes':cm,'quantum_vs_product':episode_difference(qa,pa,ep),
            'quantum_vs_classical':episode_difference(qa,ca,ep),'product_confirmation_oracle':product_oracle,
            'gap_above_product_oracle':float(qa.mean()-product_oracle['train_upper']),
            'noise_visibility_per_physical_sensor':robustness,
            'extra_time_control':{'accuracy_equals_quantum':True,
                'reason':'One unentangled sensor per channel with four sequential coherent phase interactions prepares exactly the GHZ logical state.',
                'time_cost':'Four exposure durations instead of one; removes the entangled-sensing advantage if this extra time is permitted.'}}
    write('confirmation.json',result)
    np.savez_compressed(OUT/'final_classifier.npz',quantum_effects=qe,product_effects=pe,
         quantum_unitary=povm_unitary(qe),ramsey_axes=ramsey['axes'],ramsey_lookup=ramsey['lookup'],
         mean=d['sensor_mean'],std=d['sensor_std'],columns=[3,4],strength=.4,copies=4)
    print(json.dumps(result,indent=2),flush=True)


def flight(episodes=16,balanced=False):
    import gymnasium as gym
    saved=np.load(OUT/('balanced_classifier.npz' if balanced else 'final_classifier.npz'))
    mean,std=saved['mean'],saved['std'];columns=saved['columns']
    model={'axes':saved['ramsey_axes'],'lookup':saved['ramsey_lookup']} if not balanced else None
    strength,copies=float(saved['strength']),int(saved['copies'])
    effects=saved['quantum_effects']
    results={}
    for name in (['quantum','product_ceiling_decoder'] if balanced else ['quantum','classical','product_ceiling_decoder']):
        rows=[]
        for seed in range(3000,3000+episodes):
            env=gym.make('LunarLander-v3');state,_=env.reset(seed=seed)
            rng=np.random.default_rng(810000+seed)
            total=0.
            for t in range(1000):
                phase=strength*np.arctan(((state[:6]-mean)/std)[columns])[None]
                if name=='quantum':p=action_probabilities(ghz_states(phase,copies),effects)[0]
                elif name=='classical':p=ramsey_actions(phase,model,copies)[0]
                else:p=action_probabilities(repeated_product_states(phase,copies),saved['product_effects'])[0]
                # One physical measurement outcome becomes the action. Never
                # take argmax over inaccessible exact outcome probabilities.
                action=int(rng.choice(4,p=np.maximum(p,0)/p.sum()))
                state,reward,terminated,truncated,_=env.step(action)
                total+=float(reward)
                if terminated or truncated:
                    rows.append({'seed':seed,'reward':total,'length':t+1,
                                 'outcome':'landed' if reward==100 and terminated else ('failure' if terminated else 'timeout')})
                    break
            env.close()
        results[name]={'mean_reward':float(np.mean([r['reward'] for r in rows])),
                       'landing_rate':float(np.mean([r['outcome']=='landed' for r in rows])), 'episodes':rows}
        write('flight_balanced_screen.json' if balanced else 'flight_screen.json',results)
        print(name,results[name]['mean_reward'],results[name]['landing_rate'],flush=True)


def balanced_screen():
    d=data();train,val=d['fit'],d['screen']
    columns=(2,3,4,5);strength=.7;copies=2
    x=features(d,train,columns,strength);xv=features(d,val,columns,strength)
    y,yv=d['y'][train],d['y'][val]
    q,p=ghz_states(x,copies),repeated_product_states(x,copies)
    print('Optimizing balanced quantum classifier',flush=True)
    qe,qcert=optimal_povm(q,y,balanced=True)
    print('Optimizing independent-probe ceiling',flush=True)
    pe,pcert=optimal_povm(p,y,balanced=True)
    qp=action_probabilities(ghz_states(xv,copies),qe)
    pp=action_probabilities(repeated_product_states(xv,copies),pe)
    qm,qa=measured_metrics(qp,yv,d['episodes'][val])
    pm,pa=measured_metrics(pp,yv,d['episodes'][val])
    weights=1/np.bincount(yv,minlength=4)[yv];weights=weights/weights.mean()
    result={'config':{'columns':columns,'strength':strength,'copies':copies,'sensor_qubits':8,'ancillas_max':2,
          'objective':'Equal weight for all four action classes; lateral speed, vertical speed, attitude and angular velocity'},
          'quantum_train':qcert,'product_train':pcert,'quantum_screen':qm,'product_screen':pm,
          'accuracy_comparison':episode_difference(qa,pa,d['episodes'][val]),
          'balanced_accuracy_comparison':episode_difference(qa*weights,pa*weights,d['episodes'][val])}
    write('screen_balanced_four_signals.json',result)
    np.savez_compressed(OUT/'balanced_classifier.npz',quantum_effects=qe,product_effects=pe,
                       mean=d['sensor_mean'],std=d['sensor_std'],columns=columns,strength=strength,copies=copies)
    print(json.dumps(result,indent=2),flush=True)


def multinomial_readings(probabilities,shots,rng):
    return np.asarray([rng.multinomial(shots,np.maximum(p,0)/p.sum()) for p in probabilities],dtype=np.float32)/shots


def multishot_screen(shots=8):
    """Cheap strong-classical falsifier before more quantum circuit training."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    from threadpoolctl import threadpool_limits
    d=data();train,val=d['fit'],d['screen']
    saved=np.load(OUT/'balanced_classifier.npz')
    cols=tuple(saved['columns']);strength=float(saved['strength']);copies=int(saved['copies'])
    x=features(d,train,cols,strength);xv=features(d,val,cols,strength)
    pq=action_probabilities(ghz_states(x,copies),saved['quantum_effects'])
    pqv=action_probabilities(ghz_states(xv,copies),saved['quantum_effects'])
    rng=np.random.default_rng(13791)
    repeats=8
    qfit=multinomial_readings(np.tile(pq,(repeats,1)),shots,rng)
    # X-basis Ramsey readout: r*shots independent probes per physical signal,
    # exactly the same total sensor interactions as the quantum batches.
    cfit=rng.binomial(copies*shots,np.tile((1+np.sin(x))/2,(repeats,1)))/(copies*shots)
    labels=np.tile(d['y'][train],repeats)
    models={}
    with threadpool_limits(limits=2):
        for name,fit in [('quantum',qfit),('classical',cfit)]:
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1.,random_state=71)
            model.fit(fit,labels);models[name]=model
    rows={name:[] for name in models}
    # Multiple independent sensor draws quantify inference sampling, without
    # re-training or selecting favorable measurement realizations.
    for seed in [101,102,103]:
        rng=np.random.default_rng(seed)
        qval=multinomial_readings(pqv,shots,rng)
        cval=rng.binomial(copies*shots,(1+np.sin(xv))/2)/(copies*shots)
        with threadpool_limits(limits=2):
            qp=models['quantum'].predict(qval);cp=models['classical'].predict(cval)
        for name,pred in [('quantum',qp),('classical',cp)]:
            rows[name].append({'seed':seed,'accuracy':float(np.mean(pred==d['y'][val])),
                'macro_f1':float(f1_score(d['y'][val],pred,average='macro'))})
    result={'config':{'shots_per_decision':shots,'sensing_qubits':8,'total_signal_interactions':8*shots,
            'model':'Both receive the same HGB training budget and eight noisy realizations per training state',
            'classical':'Independent X-basis Ramsey readings; HGB directly classifies the four observed count frequencies',
            'quantum':'Frozen balanced joint measurement; HGB classifies its four observed outcome frequencies'},
            'scores':rows,'mean_accuracy_gap':float(np.mean([r['accuracy'] for r in rows['quantum']])-np.mean([r['accuracy'] for r in rows['classical']]))}
    write('multishot_falsifier.json',result)
    print(json.dumps(result,indent=2),flush=True)


def binary_measurement(states,labels):
    """Supervised minimum-error binary quantum classifier (Helstrom training)."""
    rho=np.stack([np.einsum('bi,bj->ij',states[labels==a],states[labels==a].conj())/len(labels) for a in [0,1]])
    val,vec=np.linalg.eigh(rho[0]-rho[1])
    effect=(vec*(val>0))@vec.conj().T
    return np.stack([effect,np.eye(states.shape[1])-effect])


def binary_physical_probabilities(angles,effects,copies=4):
    """Eight sensing qubits; two-qubit trained readout; zero extra ancillas."""
    import pennylane as qml
    val,vec=np.linalg.eigh(effects[0])
    decoder=(val<=.5).astype(int)
    u=vec.conj().T
    n=copies*angles.shape[1]
    dev=qml.device('default.qubit',wires=n)
    @qml.qnode(dev)
    def circuit(row):
        for j,phase in enumerate(row):
            first=j*copies;qml.Hadamard(first)
            for k in range(1,copies):qml.CNOT([first,first+k])
            for k in range(copies):qml.RZ(phase,first+k)
            for k in range(copies-1,0,-1):qml.CNOT([first,first+k])
            qml.Hadamard(first);qml.S(first)
        qml.QubitUnitary(u,wires=[0,copies])
        return qml.probs(wires=[0,copies])
    raw=np.asarray([circuit(row) for row in angles])
    return raw@np.eye(2)[decoder]


def burn_screen(strength=.4):
    d=data();train=d['fit'];val=d['screen']
    train=train[np.isin(d['y'][train],[0,2])];val=val[np.isin(d['y'][val],[0,2])]
    columns=(1,3);copies=4
    x=features(d,train,columns,strength);xv=features(d,val,columns,strength)
    y=(d['y'][train]==2).astype(int);yv=(d['y'][val]==2).astype(int)
    qe=binary_measurement(ghz_states(x,copies),y)
    pe=binary_measurement(repeated_product_states(x,copies),y)
    qp=action_probabilities(ghz_states(xv,copies),qe)
    pp=action_probabilities(repeated_product_states(xv,copies),pe)
    qa=qp[np.arange(len(yv)),yv];pa=pp[np.arange(len(yv)),yv]
    result={'config':{'columns':columns,'copies':copies,'strength':strength,'sensing_qubits':8,
            'task':'Vertical burn/coast sub-policy, expert labels 0 and 2; identical independent attitude stabilizer used in flight',
            'readout':'Learned binary projective measurement, no additional readout ancilla required'},
            'train_rows':len(train),'screen_rows':len(val),'quantum_accuracy':float(qa.mean()),
            'product_joint_accuracy':float(pa.mean()),'comparison':episode_difference(qa,pa,d['episodes'][val])}
    tag=f'burn_s{strength:g}'
    write(tag+'.json',result)
    np.savez_compressed(OUT/(tag+'.npz'),quantum_effects=qe,product_effects=pe,
        mean=d['sensor_mean'],std=d['sensor_std'],columns=columns,strength=strength,copies=copies)
    print(json.dumps(result,indent=2),flush=True)


def actuator_fault(env,action,delta_v):
    if action!=2 or delta_v==0:return
    body=env.unwrapped.lander
    # Observation vy = physical vy * (400/30/2)/50. Convert the
    # specified normalized velocity impulse back to Box2D momentum.
    impulse=float(delta_v)*7.5*body.mass
    body.ApplyLinearImpulse((-np.sin(body.angle)*impulse,np.cos(body.angle)*impulse),body.worldCenter,True)


def burn_flight(strength=.4,episodes=16,start_seed=4000,only=None,output='burn_flight_screen.json',fault_amplitude=0.):
    import gymnasium as gym
    saved=np.load(OUT/f'burn_s{strength:g}.npz')
    model=saved
    results={}
    for name in ([only] if only else ['quantum','product_joint']):
        rows=[]
        for seed in range(start_seed,start_seed+episodes):
            env=gym.make('LunarLander-v3');obs,_=env.reset(seed=seed)
            rng=np.random.default_rng(820000+seed);total=0.
            faults=np.random.default_rng(930000+seed).uniform(-fault_amplitude,fault_amplitude,1000)
            for t in range(1000):
                phase=strength*np.arctan(((obs[:6]-model['mean'])/model['std'])[model['columns']])[None]
                state=ghz_states(phase,4) if name=='quantum' else repeated_product_states(phase,4)
                effects=model['quantum_effects'] if name=='quantum' else model['product_effects']
                p=action_probabilities(state,effects)[0]
                burn=int(rng.choice(2,p=p/p.sum()))
                # A common lateral controller uses only lateral state variables;
                # no hidden height or vertical velocity leaks into this module.
                target=np.clip(.5*obs[0]+obs[2],-.4,.4)
                correction=.5*(target-obs[4])-obs[5]
                action=2*burn
                if abs(correction)>.15 or (not burn and abs(correction)>.05):
                    action=1 if correction>0 else 3
                if obs[6] and obs[7]:action=0
                actuator_fault(env,action,faults[t])
                obs,reward,terminated,truncated,_=env.step(action);total+=float(reward)
                if terminated or truncated:
                    rows.append({'seed':seed,'reward':total,'length':t+1,
                                 'outcome':'landed' if terminated and reward==100 else ('failure' if terminated else 'timeout')})
                    break
            env.close()
        results[name]={'fault_amplitude_normalized_delta_v':fault_amplitude,'mean_reward':float(np.mean([r['reward'] for r in rows])),
                       'landing_rate':float(np.mean([r['outcome']=='landed' for r in rows])),'episodes':rows}
        write(output,results)
        print(name,results[name]['mean_reward'],results[name]['landing_rate'],flush=True)


def classical_memory_falsifier(episodes=8,particles=512,start_seed=4000,output='classical_memory_falsifier.json',fault_amplitude=0.):
    """Conventional sensor + learned dynamics + Bayesian memory + learned policy."""
    import gymnasium as gym
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    d=data();saved=np.load(OUT/'burn_s0.4.npz')
    pool=d['fit_pool'];states=d['x'];labels=d['y'];episode_ids=d['episodes']
    # Fit dynamics on valid consecutive, airborne transitions from training
    # episodes only. The observer sees its own previous command and attitude.
    idx=pool[pool<len(states)-1]
    idx=idx[(episode_ids[idx]==episode_ids[idx+1]) & (states[idx,6:].sum(1)==0) & (states[idx+1,6:].sum(1)==0)]
    regressors=np.column_stack([np.ones(len(idx)),(labels[idx]==2)*np.cos(states[idx,4]),
                               np.isin(labels[idx],[1,3]),states[idx,3]])
    target=states[idx+1,3]-states[idx,3]
    coef=np.linalg.lstsq(regressors,target,rcond=None)[0]
    process_std=max(.003,float(np.std(target-regressors@coef)))
    # Initial-state prior learned from the starts of training trajectories.
    starts=pool[np.r_[True,np.diff(pool)!=1] | np.r_[True,np.diff(episode_ids[pool])!=0]]
    prior=states[starts][:,[1,3]]
    fit=d['fit'][np.isin(labels[d['fit']],[0,2])]
    policy=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1.,random_state=71)
    rows=[]
    with threadpool_limits(limits=2):
        policy.fit(states[fit][:,[1,3]],(labels[fit]==2).astype(int))
        for seed in range(start_seed,start_seed+episodes):
            env=gym.make('LunarLander-v3');obs,_=env.reset(seed=seed)
            rng=np.random.default_rng(830000+seed)
            faults=np.random.default_rng(930000+seed).uniform(-fault_amplitude,fault_amplitude,1000)
            cloud=prior[rng.integers(len(prior),size=particles)].astype(float).copy()
            weights=np.ones(particles)/particles
            total=0.;last_action=None;last_angle=0.
            for t in range(1000):
                if last_action is not None:
                    delta=coef[0]+coef[1]*(last_action==2)*np.cos(last_angle)+coef[2]*(last_action in [1,3])+coef[3]*cloud[:,1]
                    cloud[:,1]+=delta+rng.normal(0,process_std,particles)
                    if last_action==2 and fault_amplitude>0:
                        cloud[:,1]+=rng.uniform(-fault_amplitude,fault_amplitude,particles)*np.cos(last_angle)
                    cloud[:,0]+=.0225*cloud[:,1]+rng.normal(0,.0005,particles)
                true_phase=.4*np.arctan(((obs[:6]-saved['mean'])/saved['std'])[[1,3]])
                counts=rng.binomial(4,(1+np.sin(true_phase))/2)
                phase=.4*np.arctan((cloud-saved['mean'][[1,3]])/saved['std'][[1,3]])
                plus=((1+np.sin(phase))/2).clip(1e-8,1-1e-8)
                likelihood=np.prod(plus**counts*(1-plus)**(4-counts),axis=1)
                weights*=likelihood
                weights+=1e-200;weights/=weights.sum()
                burn=int(np.sum(weights*policy.predict_proba(cloud)[:,1])>.5)
                correction=.5*(np.clip(.5*obs[0]+obs[2],-.4,.4)-obs[4])-obs[5]
                action=2*burn
                if abs(correction)>.15 or (not burn and abs(correction)>.05):action=1 if correction>0 else 3
                if obs[6] and obs[7]:action=0
                if 1/np.sum(weights**2)<particles/2:
                    points=(np.arange(particles)+rng.random())/particles
                    selected=np.searchsorted(np.cumsum(weights),points).clip(max=particles-1)
                    cloud=cloud[selected].copy();weights[:]=1/particles
                last_action,last_angle=action,float(obs[4])
                actuator_fault(env,action,faults[t])
                obs,reward,terminated,truncated,_=env.step(action);total+=float(reward)
                if terminated or truncated:
                    rows.append({'seed':seed,'reward':total,'length':t+1,
                                 'outcome':'landed' if terminated and reward==100 else ('failure' if terminated else 'timeout')})
                    break
            env.close()
            print('Classical observer',seed,rows[-1]['reward'],rows[-1]['outcome'],flush=True)
    result={'configuration':{'sensing_qubits':8,'exposures_per_frame':1,'sensor_readings':'Four independent X-basis readings of height and vertical velocity',
            'observer':'Particle filter with dynamics fitted on training trajectories and own prior commands',
            'policy':'HGB trained on true height/vertical-speed inputs from the identical public burn/coast training subset; applied to the inferred state distribution',
            'particles':particles,'dynamics_coefficients':coef.tolist(),'process_std':process_std,
            'known_fault_uniform_amplitude':fault_amplitude,
            'readout_resource':'Same eight conventional probes per frame; past outcomes stored in classical memory'},
            'mean_reward':float(np.mean([r['reward'] for r in rows])),
            'landing_rate':float(np.mean([r['outcome']=='landed' for r in rows])),'episodes':rows}
    write(output,result)
    print(json.dumps(result,indent=2),flush=True)


def burn_confirmation():
    # Fresh sensor-study data bank, distinct from all previous sensing screens
    # and the earlier 2-signal, 4-action confirmation.
    frozen={'candidate':'burn_s0.4','strength':.4,'copies':4,'columns':[1,3],
        'training':'Same fixed 1635 public burn/coast examples, no further fit',
        'confirmation':'Original test episodes, not previously used in this sensor search',
        'flight_protocol':{'first_look':32,'max_episodes':100,'start_seed':5000,
            'alpha_per_look':.025,'comparison':'Frozen quantum controller vs learned-dynamics classical observer',
            'stop':'Stop for a clear failure or a two-sided paired exact sign-test p<.025 with positive reward difference. Otherwise extend to at most 100 episodes.'}}
    write('burn_frozen.json',frozen)
    d=data();val=d['test'];val=val[np.isin(d['y'][val],[0,2])]
    saved=np.load(OUT/'burn_s0.4.npz')
    x=features(d,val,(1,3),.4);y=(d['y'][val]==2).astype(int)
    qp=action_probabilities(ghz_states(x,4),saved['quantum_effects'])
    pp=action_probabilities(repeated_product_states(x,4),saved['product_effects'])
    qa=qp[np.arange(len(y)),y];pa=pp[np.arange(len(y)),y]
    oracle=binary_measurement(repeated_product_states(x,4),y)
    oracle_score=float(correct_probability(repeated_product_states(x,4),y,oracle).mean())
    result={'frozen':frozen,'rows':len(val),'episodes':len(np.unique(d['episodes'][val])),
        'quantum_accuracy':float(qa.mean()),'product_joint_accuracy':float(pa.mean()),
        'comparison':episode_difference(qa,pa,d['episodes'][val]),
        'product_confirmation_oracle_accuracy':oracle_score,
        'gap_above_product_oracle':float(qa.mean()-oracle_score)}
    write('burn_confirmation.json',result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['screen','parallel','confirm','flight','balanced','flight-balanced','multishot','burn','burn-flight','memory','burn-confirm','confirm-flights','fault'])
    parser.add_argument('--strength',type=float,default=.4)
    parser.add_argument('--copies',type=int,default=3)
    args=parser.parse_args()
    if args.command=='screen':initial_screen()
    if args.command=='parallel':parallel_screen(args.strength,args.copies)
    if args.command=='confirm':confirm()
    if args.command=='flight':flight()
    if args.command=='balanced':balanced_screen()
    if args.command=='flight-balanced':flight(episodes=12,balanced=True)
    if args.command=='multishot':multishot_screen()
    if args.command=='burn':burn_screen(args.strength)
    if args.command=='burn-flight':burn_flight(args.strength)
    if args.command=='memory':classical_memory_falsifier()
    if args.command=='burn-confirm':burn_confirmation()
    if args.command=='confirm-flights':
        burn_flight(episodes=32,start_seed=5000,only='quantum',output='burn_flight_quantum_32.json')
        classical_memory_falsifier(episodes=32,start_seed=5000,output='burn_flight_classical_memory_32.json')
    if args.command=='fault':
        burn_flight(episodes=8,start_seed=6000,only='quantum',output='fault_quantum_8.json',fault_amplitude=.028)
        classical_memory_falsifier(episodes=8,start_seed=6000,output='fault_classical_memory_8.json',fault_amplitude=.028)


if __name__=='__main__':main()
