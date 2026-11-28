"""Build figures, readable report and a portable HTML results viewer."""
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .experiment import MODELS

ROOT=Path('results')
LABELS={'linear':'Linear','tiny_mlp':'Tiny MLP','mlp':'MLP','q1':'Q1: no CNOT','q2':'Q2: ring','q3':'Q3: re-upload','matched_mlp':'Matched MLP','q4':'Q4: 8 readouts'}


def read(name):
    return json.loads((ROOT/name).read_text())


def main():
    plt.rcParams.update({'figure.facecolor':'#ffffff','axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.titleweight':'bold','savefig.dpi':180})
    selected=read('selected.json')
    manifest=json.loads(Path('data/split_manifest.json').read_text())
    records={n:[json.loads(p.read_text()) for p in ROOT.glob(f'{n}_*.json')] for n in MODELS}
    records={n:rs for n,rs in records.items() if rs}
    rollout={n:read(f'rollouts_{n}.json') for n in selected}
    noise=read('noise.json')
    qname=noise['model']
    names=list(records)
    colors=['#44b7a8' if n.startswith('q') else '#77879c' for n in names]
    fig,ax=plt.subplots(figsize=(10,4.8))
    at=np.arange(len(names))
    for offset,key,label,color in [(-.18,'accuracy','Accuracy','#315b87'),(.18,'macro_f1','Macro-F1','#34a892')]:
        means=[np.mean([r['test'][key] for r in records[n]]) for n in names]
        stds=[np.std([r['test'][key] for r in records[n]],ddof=1) for n in names]
        ax.bar(at+offset,means,.35,yerr=stds,label=label,color=color,capsize=3)
    ax.set(xticks=at,xticklabels=[LABELS[n] for n in names],ylim=(0,1),ylabel='Held-out score',title='Expert action prediction: mean and SD over three training seeds')
    ax.tick_params(axis='x',rotation=25)
    ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(ROOT/'classification.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    rewards=np.array([rollout[n]['mean_reward'] for n in names])
    intervals=np.array([rollout[n]['reward_ci95'] for n in names])
    axes[0].bar(at,rewards,color=colors,yerr=np.stack((rewards-intervals[:,0],intervals[:,1]-rewards)),capsize=3)
    axes[0].axhline(200,color='#bb6677',ls='--',label='200 reward reference')
    axes[0].set(ylabel='Mean episode reward',title='LunarLander-v3 transfer: 100 paired seeds')
    rates=np.array([rollout[n]['landing_rate']*100 for n in names])
    rate_intervals=100*np.array([rollout[n]['landing_ci95'] for n in names])
    axes[1].bar(at,rates,color=colors,yerr=np.maximum(0,np.stack((rates-rate_intervals[:,0],rate_intervals[:,1]-rates))),capsize=3)
    axes[1].set(ylabel='Landing rate (%)',ylim=(0,105),title='Environment terminal success (+100)')
    for ax in axes:
        ax.set_xticks(at,[LABELS[n] for n in names],rotation=30,ha='right')
    fig.tight_layout();fig.savefig(ROOT/'rollouts.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for n,c in zip(['q1','q2','q3'],['#506a91','#249c91','#e6a257']):
        for j,r in enumerate(records[n]):
            axes[0].plot([h['epoch'] for h in r['history']],[h['val_loss'] for h in r['history']],color=c,alpha=.6,label=LABELS[n] if j==0 else None)
    axes[0].set(xlabel='Epoch',ylabel='Validation cross entropy',title='Controlled circuit ablations')
    axes[0].legend(frameon=False)
    axes[1].bar(['Q1','Q2','Q3'],[np.mean([r['test']['macro_f1'] for r in records[n]]) for n in ['q1','q2','q3']],color=['#506a91','#249c91','#e6a257'])
    axes[1].set(ylabel='Macro-F1',ylim=(0,1),title='Same 52 parameters and demonstrations')
    fig.tight_layout();fig.savefig(ROOT/'ablations.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    shots=[128,512,1024]
    acc=[np.mean([r['accuracy'] for r in noise['shots'][str(s)]['classification_repetitions']]) for s in shots]
    agree=[np.mean([r['agreement'] for r in noise['shots'][str(s)]['classification_repetitions']]) for s in shots]
    axes[0].plot(shots,acc,'o-',label='Accuracy');axes[0].plot(shots,agree,'o-',label='Action agreement')
    axes[0].axhline(noise['analytic']['accuracy'],ls='--',color='gray',label='Analytic accuracy')
    axes[0].set(xlabel='Measurement shots',ylabel='Fraction',title=f'Finite-shot inference: {qname.upper()}');axes[0].legend(frameon=False)
    axes[1].plot(shots,[noise['shots'][str(s)]['rollouts']['mean_reward'] for s in shots],'o-',color='#249c91')
    axes[1].axhline(rollout[qname]['mean_reward'],ls='--',color='gray',label='Analytic reward')
    axes[1].set(xlabel='Measurement shots',ylabel='Mean episode reward',title='100 paired seeds per shot budget');axes[1].legend(frameon=False)
    fig.tight_layout();fig.savefig(ROOT/'shots.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,n in zip(axes,[qname,'mlp']):
        r=next(r for r in records[n] if r['seed']==selected[n])
        cm=np.array(r['test']['confusion_matrix'])
        normalized=cm/cm.sum(1,keepdims=True)
        ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):
                ax.text(j,i,f'{normalized[i,j]:.0%}',ha='center',va='center',color='white' if normalized[i,j]>.5 else 'black')
        ax.set(xticks=range(4),yticks=range(4),xlabel='Predicted action',ylabel='Expert action',title=LABELS[n])
    fig.suptitle('Confusion matrices: row-normalized held-out expert decisions')
    fig.tight_layout();fig.savefig(ROOT/'confusion.png');plt.close(fig)
    rows=[]
    for n in names:
        rs=records[n]; rr=rollout[n]
        rows.append({'model':n,'parameters':rs[0]['parameters'],'accuracy_mean':float(np.mean([r['test']['accuracy'] for r in rs])),
                     'accuracy_sd':float(np.std([r['test']['accuracy'] for r in rs],ddof=1)),
                     'macro_f1_mean':float(np.mean([r['test']['macro_f1'] for r in rs])),
                     'train_seconds_mean':float(np.mean([r['train_seconds'] for r in rs])),
                     'mean_reward':rr['mean_reward'],'reward_ci95':rr['reward_ci95'],'landing_rate':rr['landing_rate'],
                     'solved_episode_rate':rr['solved_episode_rate'],'selected_seed':selected[n]})
    with (ROOT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    table='| Model | Parameters | Accuracy (mean ± SD) | Macro-F1 | Train seconds | v3 reward [95% CI] | Landed | Reward ≥200 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in rows:
        lo,hi=r['reward_ci95']
        table+=f"| {LABELS[r['model']]} | {r['parameters']} | {r['accuracy_mean']:.3f} ± {r['accuracy_sd']:.3f} | {r['macro_f1_mean']:.3f} | {r['train_seconds_mean']:.1f} | {r['mean_reward']:.1f} [{lo:.1f}, {hi:.1f}] | {r['landing_rate']:.0%} | {r['solved_episode_rate']:.0%} |\n"
    bestq=next(r for r in rows if r['model']==qname)
    mlp=next(r for r in rows if r['model']=='mlp')
    byname={r['model']:r for r in rows}
    effects=[]
    for a,b,label in [('q1','q2','Adding ring CNOTs'),('q2','q3','Adding data re-uploading')]:
        f1_delta=(byname[b]['macro_f1_mean']-byname[a]['macro_f1_mean'])*100
        reward_delta=byname[b]['mean_reward']-byname[a]['mean_reward']
        effects.append(f'- {label} changed mean held-out macro-F1 by {f1_delta:+.1f} percentage points and selected-checkpoint mean rollout reward by {reward_delta:+.1f}.')
    effects.append(f"- The selected quantum policy's mean reward differed from the larger MLP by {bestq['mean_reward']-mlp['mean_reward']:+.1f}; the paired episode interval is {read('paired.json')[qname]['paired_episode_ci95']}. This interval is conditional on the selected checkpoints.")
    effects.append(f"- The linear baseline achieved {byname['linear']['mean_reward']:.1f} mean reward with only 36 parameters, versus {bestq['mean_reward']:.1f} for the selected quantum policy's nominal {bestq['parameters']} parameters. Parameter count alone does not establish a useful advantage.")
    effects.append(f"- Exploratory Q4 changed mean macro-F1 by {(byname['q4']['macro_f1_mean']-byname['q1']['macro_f1_mean'])*100:+.1f} points relative to Q1 and achieved {byname['q4']['landing_rate']:.0%} landing success. Its 69-parameter classical control achieved {byname['matched_mlp']['landing_rate']:.0%} landing success and {byname['matched_mlp']['macro_f1_mean']:.3f} macro-F1, versus {byname['q4']['macro_f1_mean']:.3f} for Q4.")
    measured_findings='\n'.join(effects)
    failure_table='| Policy | Landed | Failure | Timeout | Mean steps | Main-engine action fraction | Mean maximum tilt (rad) |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for n in [qname,'mlp']:
        episodes=rollout[n]['episodes']
        counts={label:sum(e['outcome']==label for e in episodes) for label in ['landed','failure','timeout']}
        failure_table+=f"| {LABELS[n]} | {counts['landed']} | {counts['failure']} | {counts['timeout']} | {np.mean([e['length'] for e in episodes]):.0f} | {np.mean([e['main_fires']/e['length'] for e in episodes]):.1%} | {np.mean([e['max_abs_tilt'] for e in episodes]):.2f} |\n"
    shot_table='| Shots | Accuracy (3 measurement seeds) | Agreement with analytic actions | Mean rollout reward |\n|---|---:|---:|---:|\n'
    for s in [128,512,1024]:
        result=noise['shots'][str(s)]
        reps=result['classification_repetitions']
        shot_table+=f"| {s} | {np.mean([r['accuracy'] for r in reps]):.3f} | {np.mean([r['agreement'] for r in reps]):.3f} | {result['rollouts']['mean_reward']:.1f} |\n"
    from .experiment import load_policy
    from .models import pennylane_circuit
    qmodel,_,_=load_policy(ROOT/f'{qname}_{selected[qname]}.pt')
    import pennylane as qml
    circuit=pennylane_circuit(qmodel.theta.detach().numpy(),qmodel.entangle,qmodel.reupload,qmodel.readouts)
    figure,_=qml.draw_mpl(circuit,decimals=1)(np.zeros(8))
    figure.savefig(ROOT/'circuit.png',bbox_inches='tight',dpi=180);plt.close(figure)
    text=f'''# Quantum Pilot: Can Eight Qubits Learn to Land a Spacecraft?

Completed experiment report · 8 November 2026 · Q//Horizon 2026

## Abstract

We implemented quantum behavioral cloning for eight-dimensional LunarLander states and four discrete actions. Eight architectures, including two exploratory readout controls added after inspecting the original six-model experiment, were trained on the same 5,000 public expert demonstrations using three initialization seeds. Entire episodes were separated before preprocessing or sampling. The validation-selected quantum policy ({qname.upper()}) achieved mean test accuracy {bestq['accuracy_mean']:.1%} across training seeds. Its selected checkpoint achieved mean reward {bestq['mean_reward']:.1f} and {bestq['landing_rate']:.0%} terminal landing success over 100 fixed LunarLander-v3 seeds. The larger classical MLP achieved {mlp['mean_reward']:.1f} mean reward and {mlp['landing_rate']:.0%} landing success. These are simulated quantum circuits and a v2-to-v3 transfer test; they establish neither hardware speedup nor quantum advantage.

## Research question and prior work

Can a small variational quantum classifier imitate expert landing decisions, and do those predictions produce reliable autonomous control? Cheng et al. motivate offline quantum behavioral cloning [1]. Jerbi et al. establish parameterized quantum policies, with theoretical advantages for specially constructed problems rather than LunarLander [2]. Pérez-Salinas et al. motivate repeated input encoding [3]. McClean et al. motivate caution about trainability in random deep circuits [4]; our shallow model does not by itself demonstrate or disprove a barren plateau. Ross et al. explain why behavioral-cloning errors can compound during closed-loop control [5]. Our experiments test entanglement and re-uploading empirically without assuming either helps.

Amir, Dekusar and Basu report sensitivity to entanglement topology in a CartPole hybrid RL study [9], with linear and cyclic structures more stable in their tested setup. That different task, learning method and model does not predict which circuit will work for offline LunarLander imitation; it motivates our controlled comparison rather than an expected win for a ring circuit.

## Dataset and leakage control

Source: NathanGavenski/LunarLander-v2 [6], revision recorded in `data/source.json`. We verified {manifest['transitions']:,} transitions in {manifest['episodes']} episodes. Observations are horizontal/vertical position, horizontal/vertical velocity, angle, angular velocity, and two leg contacts. Labels 0–3 represent coast, left orientation engine, main engine, and right orientation engine.

Episode IDs were reconstructed from `episode_starts`. With split seed 2026, 800 complete episodes were assigned to training, 100 to validation and 100 to test. The exact IDs and class counts are saved in `data/split_manifest.json`. The fit sample class counts (actions 0–3) were {manifest['class_counts']['fit']}. All models used the identical sampled training indices; validation and test used every transition in their assigned episodes. Rewards were excluded from model inputs.

Only the first six features were standardized, using all training-episode observations; values were clipped to [-3,3]. Classical policies received these clipped standardized features and unchanged binary contacts. Quantum encodings additionally map continuous inputs by π/3 and contacts by π. No label balancing or augmentation was applied. Majority-action accuracy is {max(manifest['class_counts']['test'])/sum(manifest['class_counts']['test']):.1%} on the held-out test set.

## Models and optimization

Q1, Q2 and Q3 use eight qubits, two layers of trainable RY then RZ rotations per wire, four Pauli-Z expectation values and a 4→4 linear readout: 32 circuit parameters plus 20 head parameters. Q1 has no entangling gates and a single encoding. Q2 adds sequential ring CNOTs. Q3 repeats the encoding before each layer. All begin in |0⟩⁸. Each entangling layer has eight CNOTs. Q2/Q3 have 16 CNOTs in total; Q3 uses 16 input RY gates, versus eight for Q1/Q2. The ring sequence has shared wires and must not be interpreted as eight simultaneous gates.

The classical controls are an 8→4 linear classifier (36 parameters), an 8→4→4 tanh network (56 parameters), and an 8→64→64→4 tanh network (4,996 parameters). The tiny MLP approximately matches the quantum parameter budget. A parameter count is not a runtime or expressive-capacity equivalence.

After inspecting Q1's missing feature access and the original models' poor control, we added exploratory Q4: the same unentangled two-layer circuit with all eight Z observables and an 8→4 head (68 nominal parameters). Its additional classical control is an 8→5→4 tanh MLP (69 parameters). Q4 changes both readout information and head size, so its result is not a pure entanglement ablation. The original Q1–Q3 comparisons remain intact. Because this refinement was motivated during the study after earlier test results were visible, Q4's results on the reused test sets are exploratory, not a fresh independent confirmation. No further architecture changes were selected using those test results.

All policies use cross-entropy and Adam (learning rate 0.01, batch size 128, maximum 40 epochs, patience seven). Initialization seeds are 7, 17 and 27. Quantum angles start with independent normal noise of standard deviation 0.05. Checkpoints minimize validation cross-entropy; the same criterion selects one training seed per architecture and the final quantum architecture. Test metrics never control training or selection. An equal epoch cap is an equal update budget, not an equal wall-clock budget. No hyperparameter search was performed.

Implementation change from the proposal: training uses a custom exact PyTorch state-vector simulator to batch circuits on the local NVIDIA GPU. PennyLane is the independent reference implementation. All three circuit variants were checked against PennyLane at nontrivial rotations; normalization, finite-difference gradients, finite-shot sampling and CUDA backpropagation were tested. This remains classical simulation of a quantum circuit. Inference uses the stored scaler and deterministic argmax.

![Selected quantum circuit](circuit.png)

The circuit diagram shows the selected architecture at a zero input with learned rotations rounded for display. During inference each encoding angle varies with the spacecraft state; the drawing's zero encoding angles are illustrative only.

## Main results

{table}

### Measured findings

{measured_findings}

Classification statistics average all three training seeds; the reported rollout score uses the checkpoint selected by validation, not an average across training seeds. Timing includes training and per-epoch validation, but excludes dependency installation, dataset preparation, final testing and rollouts. The run configuration records the GPU, Python and PyTorch versions. Reward confidence intervals are percentile bootstrap intervals from 2,000 resamples of complete environment episodes; landing-rate error bars use 95% Wilson score intervals, which remain informative at zero or 100 observed successes. These describe variation across environment seeds conditional on a selected trained checkpoint, not uncertainty across all possible training runs.

The supplementary training jobs overlapped the end of the original GPU experiments, so elapsed training times are descriptive rather than a controlled isolated throughput benchmark. They must not be interpreted as a hardware-speed comparison.

![Classification](classification.png)

![Autonomous control](rollouts.png)

All eight selected policies use environment seeds 1000–1099. A landing means the environment terminated with its +100 sleeping-body success reward; a return ≥200 is reported separately. Failures include collision and out-of-bounds termination; they are not all labeled crashes. Timeouts are separate in the raw per-episode records. Fuel counts, episode lengths and maximum absolute tilt are also recorded. Paired reward differences versus the larger MLP and episode bootstrap intervals are in `paired.json`.

## Circuit ablations and architectural limitations

![Circuit experiments](ablations.png)

Q1→Q2 isolates adding ring CNOTs; Q2→Q3 isolates repeated encoding at a fixed trainable depth and parameter count. Compare offline means across the three matched initialization seeds and the validation-selected rollout results above. These experiments do not prove a general advantage from entanglement.

A structural limitation is visible before training: with no entanglement and only Z0–Z3 readouts, Q1 cannot use input features on wires 4–7 (angle, angular velocity and leg contacts). Its head never observes those independent wires. Thus Q1→Q2 also changes which input variables can influence the measured features; a gain cannot be attributed purely to entanglement as a computational resource. An eight-observable unentangled readout with an adjusted classical control would be a useful follow-up, but would change the specified parameter budget. The fixed angle map also identifies -π and +π up to global phase for a single RY encoding, losing information at clipped extremes.

The reported 52 parameters (68 in Q4) are nominal trainable tensor entries. The final layer's RZ rotations cannot change these computational-basis probabilities before a CNOT permutation, so those eight angles are unobservable in all variants. Q1 additionally contains unused independent-wire parameters. Zero gradients for such entries are structural, rather than evidence of a barren plateau. Removing redundant rotations would be a sensible future refinement; the current implementation preserves the proposal's specified circuit for controlled comparisons. Q4 is unentangled and can be simulated efficiently as independent single-qubit states; successful behavior from Q4 would still not demonstrate an intrinsically quantum computational advantage.

## Finite-shot measurements

![Shot experiment](shots.png)

The final quantum architecture was selected on validation cross-entropy before evaluating shot budgets. We sampled shared computational-basis outcomes from the exact state probabilities, then averaged its {qmodel.readouts} measured Z observables over 128, 512 or 1,024 shots. Shared bitstrings preserve correlations between the commuting measurements. This is finite measurement sampling, not depolarizing noise, gate errors, readout errors or physical hardware execution. Offline scores and action agreement were repeated for three measurement seeds (7000–7002). Each shot budget also received 100 complete rollouts with sampling seed 8000; rollout sampling was not repeated, so its sampling uncertainty is not separately estimated. No noise-aware retraining was performed.

{shot_table}

## Failure analysis

![Confusion matrices](confusion.png)

The row-normalized confusion matrices identify engine commands confused with coast or other thrust. Expert-state classification and closed-loop reward answer different questions. A small decision error may lead to an unfamiliar state and a long sequence of subsequent mistakes. Different action choices can also be equally useful, so a label mismatch is not automatically a control failure. Recorded videos and trace files provide qualitative examples; aggregate results remain the quantitative evidence. The demo selection rule takes the first seed in each available outcome category rather than maximizing reward.

{failure_table}

The action fraction averages each episode's main-engine fraction rather than weighting long episodes more heavily. Tilt is the absolute angle reported by the environment and is not wrapped to [-π,π]. These observed failure patterns support a diagnosis of control instability; they do not isolate its cause from limited training data, circuit features and environment transfer. Entangling gates can mix features into parity-like observables and re-uploading changes the circuit's frequency content, but this study does not identify either as the causal reason for a score change.

## Version compatibility and limits

The demonstrations were generated in LunarLander-v2, while autonomous evaluation uses maintained Gymnasium LunarLander-v3 [7]. The eight-input/four-action format is compatible, but matching shapes do not establish identical dynamics. No original PPO checkpoint was supplied or evaluated on v3, and we did not install a legacy v2 simulator. Therefore rollout results are explicitly a transfer test, and poor control cannot be attributed solely to the quantum architecture. Matched-v2 rollouts and expert-v3 reference results remain follow-up validation, not completed experiments.

The training subset is only 5,000 transitions; depth and dataset-size sweeps were optional and are not claimed. Three seeds provide a limited view of optimization variation. Only the validation-selected seed for each model received rollout evaluation. Episode-based holdout reduces temporal leakage but does not guarantee a new expert or a new task distribution. Bootstrap intervals from a fixed test seed bank are descriptive. GPU simulation timing does not forecast quantum hardware latency, and there is no evidence here for quantum speedup, sample efficiency or a competition award. The full judging rubric was not supplied.

## Conclusion

Under the specified data and optimization budget, the selected quantum policy achieved {bestq['landing_rate']:.0%} terminal landing success in the v3 transfer test, compared with {mlp['landing_rate']:.0%} for the larger classical MLP. These results do not establish a useful quantum advantage. They establish a reproducible implementation and expose why offline action accuracy is insufficient evidence for autonomous control. The additional readout experiment addresses one concrete architectural limitation, while its exploratory status limits claims of confirmation. Removal of redundant gates, alternative feature encodings and expert-labeled recovery states are justified follow-up experiments, rather than achievements claimed by this submission. The outcome does not rule out other quantum architectures or larger training budgets.

## Reproduction and deliverables

See `README.md` for environment setup and commands. Data hash and episode IDs are preserved. Model files include preprocessing parameters; JSON files retain epoch histories, selected checkpoints and every rollout. `summary.csv` contains the comparison table. The five figures and portable HTML report can be opened without a server. The demo command records actual policies with paired seeds and telemetry. AI assistance was used for implementation, literature verification, debugging and report drafting; empirical values were generated by the saved experiment code. No external implementation code was copied.

## References

1. Cheng, Zhang, Shen and Tao. *Quantum Imitation Learning*. https://arxiv.org/abs/2304.02480
2. Jerbi et al. *Parametrized Quantum Policies for Reinforcement Learning*. https://arxiv.org/abs/2103.05577
3. Pérez-Salinas et al. *Data Re-uploading for a Universal Quantum Classifier*. https://arxiv.org/abs/1907.02085
4. McClean et al. *Barren Plateaus in Quantum Neural Network Training Landscapes*. https://arxiv.org/abs/1803.11173
5. Ross, Gordon and Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. https://proceedings.mlr.press/v15/ross11a.html
6. NathanGavenski. *LunarLander-v2 expert demonstrations* (MIT). https://huggingface.co/datasets/NathanGavenski/LunarLander-v2
7. Farama Foundation. *Lunar Lander environment documentation*. https://gymnasium.farama.org/environments/box2d/lunar_lander/
8. PennyLane. *PyTorch interface*. https://docs.pennylane.ai/en/stable/introduction/interfaces/torch.html
9. Amir, Dekusar and Basu. *Effect of Hybrid Model Structure on Reinforcement Learning Performance*. QTML 2025. https://research.ibm.com/publications/effect-of-hybrid-model-structure-on-reinforcement-learning-performance
'''
    (ROOT/'REPORT.md').write_text(text,encoding='utf-8')
    from markdown_it import MarkdownIt
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    body=md.render(text)
    videos=''.join(f'<figure><video controls preload="metadata" src="{p.name}"></video><figcaption>Actual paired rollout · {p.stem.replace("demo_seed_","seed ")}</figcaption></figure>' for p in ROOT.glob('demo_seed_*.mp4'))
    css='body{margin:0;background:#f0f4f7;color:#142436;font:17px/1.65 system-ui}main{max-width:1100px;margin:auto;padding:60px 40px;background:white}h1{font-size:44px;line-height:1.15}h2{margin-top:50px;color:#126b67}img,video{width:100%;height:auto}table{font-size:13px;border-collapse:collapse;width:100%}th,td{padding:10px 8px;border-bottom:1px solid #d8e2e8;text-align:left}a{color:#126b67}code{font-size:14px}figure{margin:30px 0}@media print{main{padding:0}h2{break-after:avoid}img,table{break-inside:avoid}}'
    (ROOT/'REPORT.html').write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Quantum Pilot — Results</title><style>{css}</style><main>{body}<h2>Recorded demonstration</h2>{videos}</main></html>',encoding='utf-8')
    print('Saved report, five figures and summary.csv')


if __name__=='__main__':
    main()
