"""Paired closed-loop transfer from LunarLander-v2 demonstrations to v3."""

import numpy as np

ROLLOUT_SEEDS = tuple(range(4200, 4240))
REPLAY_POLICIES = ("rbf_baseline", "quantum_baseline", "quantum_reflection_kernel")


def geometry(world):
    surface = [world.sky_polys[0][0], *(polygon[1] for polygon in world.sky_polys)]
    return {
        "surface": [[round(float(x), 5), round(float(y), 5)] for x, y in surface],
        "pad": [float(world.helipad_x1), float(world.helipad_x2), float(world.helipad_y)],
    }


def pose(world, action, reward):
    body = world.lander
    return [round(float(body.position.x), 5), round(float(body.position.y), 5),
            round(float(body.angle), 5), action, round(reward, 3)]


def batch_flights(policy, seeds):
    import gymnasium as gym

    records = []
    traces = []
    envs = []
    obs = []
    try:
        for seed in seeds:
            env = gym.make("LunarLander-v3")
            envs.append(env)
            obs.append(env.reset(seed=seed)[0])
            records.append({"seed": seed, "reward": 0.0, "steps": 0, "side_actions": 0})
            traces.append({**geometry(env.unwrapped), "frames": [pose(env.unwrapped, 0, 0.0)]})
        active = list(range(len(seeds)))
        while active:
            actions = policy.scores(np.stack([obs[i] for i in active])).argmax(1)
            remaining = []
            for i, action in zip(active, actions.tolist()):
                env, record = envs[i], records[i]
                obs[i], reward, terminated, truncated, _ = env.step(action)
                record["reward"] += reward
                record["steps"] += 1
                record["side_actions"] += action in (1, 3)
                traces[i]["frames"].append(pose(env.unwrapped, action, record["reward"]))
                if terminated or truncated:
                    record["outcome"] = ("landed" if reward == 100 and terminated else
                                         "crash" if terminated and env.unwrapped.game_over else
                                         "out_of_bounds" if terminated else "timeout")
                else:
                    remaining.append(i)
            active = remaining
    finally:
        for env in envs:
            env.close()
    return records, traces


def paired_landing_change(candidate, baseline):
    differences = np.array([int(a["outcome"] == "landed") - int(b["outcome"] == "landed")
                            for a, b in zip(candidate, baseline)])
    rng = np.random.default_rng(778)
    sampling = rng.choice(differences, size=(4000, len(differences)), replace=True)
    return {"points": float(100 * differences.mean()),
            "paired_95_points": (100 * np.quantile(sampling.mean(1), [.025, .975])).tolist()}


def select_replay(records):
    """Pick the earliest seed in the first available contrast category."""
    quantum = records["quantum_baseline"]
    mirror = records["quantum_reflection_kernel"]
    classical = records["rbf_baseline"]
    for i, (a, b) in enumerate(zip(quantum, mirror)):
        if (a["outcome"] == "landed") != (b["outcome"] == "landed"):
            return i, "first seed where reflection changes whether the quantum pilot lands"
    for i, (a, b) in enumerate(zip(classical, quantum)):
        if (a["outcome"] == "landed") != (b["outcome"] == "landed"):
            return i, "first seed where the plain classical and quantum landing outcomes differ"
    return 0, "first seed in the paired evaluation"


def flight_study(policies, training_seed):
    import gymnasium

    records, summaries, replay_traces = {}, {}, {}
    for model, methods in policies.items():
        for method, policy in methods.items():
            name = f"{model}_{method}"
            records[name], traces = batch_flights(policy, ROLLOUT_SEEDS)
            if name in REPLAY_POLICIES:
                replay_traces[name] = traces
            episodes = records[name]
            landed = sum(e["outcome"] == "landed" for e in episodes)
            summaries[name] = {"landings": landed, "flights": len(episodes),
                               "mean_reward": float(np.mean([e["reward"] for e in episodes]))}
            print(f"{name:26s} {landed:2d}/{len(episodes)} landings", flush=True)
    replay_index, selection = select_replay(records)
    return {
        "environment": "LunarLander-v3", "gymnasium": gymnasium.__version__, "simulation_hz": 50,
        "training_seed": training_seed, "seeds": ROLLOUT_SEEDS,
        "summary": summaries, "episodes": records,
        "reflection_landing_change": {
            model: paired_landing_change(records[f"{model}_reflection_kernel"], records[f"{model}_baseline"])
            for model in policies
        },
        "replay": {
            "seed": ROLLOUT_SEEDS[replay_index], "selection": selection,
            "policies": {name: {**records[name][replay_index], **replay_traces[name][replay_index]}
                         for name in REPLAY_POLICIES},
        },
    }
