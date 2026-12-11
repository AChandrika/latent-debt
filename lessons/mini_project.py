"""The whole latent-debt project in miniature: every stage you ran, in one script, in seconds.

Mini game (same as Lessons 4-8): 10 days, two actions.
  ship      +1 point and +1 debt. Shipping at debt 3 causes an INCIDENT: -5.
  refactor  0 points, debt back to 0.
  At the end, leftover debt is subtracted. Best possible score: 7.

The stages mirror your real project:
  1. Baselines        random, greedy (always ship), teacher (the heuristic)
  2. Imitation (SFT)  learn to copy the teacher from its demonstrations
  3. DAgger           play with the student, ask the teacher what it would have done, retrain
  4. Slip test        how each policy copes when some actions are replaced at random
  5. GRPO             learn from the score itself, with a KL leash to the imitation model
  6. Results          one table, like the one in your README

Words used below:
  policy      the agent's rule for choosing actions, here a probability for each action in each state
  state       what the agent sees on a day: (day, debt)
  greedy eval always pick the most likely action (how we score a trained policy)

Run it:  python3 lessons/mini_project.py
"""

import math
import random
import statistics

DAYS, MAX_DEBT = 10, 3
ACTIONS = ["ship", "refactor"]
STATES = [(d, b) for d in range(DAYS) for b in range(MAX_DEBT + 1)]


# ---------------------------------------------------------------- the environment

def step(day, debt, action):
    if action == "ship":
        if debt == MAX_DEBT:
            reward = -5                              # incident
        else:
            reward, debt = 1, debt + 1
    else:
        reward, debt = 0, 0
    if day == DAYS - 1:
        reward -= debt
    return reward, debt


def run(choose, slip=0.0, rng=None):
    """Play one episode. choose(day, debt) -> action. slip = chance the action is swapped at random."""
    rng = rng or random.Random(0)
    debt, total, visited = 0, 0, []
    for day in range(DAYS):
        a = choose(day, debt)
        visited.append((day, debt))
        if rng.random() < slip:
            a = rng.choice(ACTIONS)
        r, debt = step(day, debt, a)
        total += r
    return total, visited


def evaluate(choose, slip=0.0, episodes=200):
    _RNG.seed(1)                                     # the random agent plays the same way every time
    return statistics.mean(run(choose, slip, random.Random(i))[0] for i in range(episodes))


# ---------------------------------------------------------------- policies

_RNG = random.Random(1)


def random_agent(day, debt):
    return _RNG.choice(ACTIONS)


def greedy_agent(day, debt):
    return "ship"


def teacher(day, debt):
    """The heuristic: refactor only when debt hits 3. Sensible, but not the best."""
    return "refactor" if debt == MAX_DEBT else "ship"


def probs(logits):
    m = max(logits.values())
    e = {a: math.exp(v - m) for a, v in logits.items()}
    z = sum(e.values())
    return {a: max(v / z, 1e-12) for a, v in e.items()}


def as_agent(theta):
    """Greedy eval of a learned policy."""
    def choose(day, debt):
        p = probs(theta[(day, debt)])
        return max(p, key=p.get)
    return choose


def new_policy():
    return {s: {a: 0.0 for a in ACTIONS} for s in STATES}


# ---------------------------------------------------------------- stage 2: imitation (SFT)

def demonstrations(episodes=50):
    """Record (state, teacher action) pairs from the teacher's own games."""
    data = []
    for i in range(episodes):
        _, visited = run(teacher, rng=random.Random(1000 + i))
        data += [(s, teacher(*s)) for s in visited]
    return data


def fit(theta, data, epochs=200, lr=0.5):
    """Supervised learning: raise the probability of the teacher's action in each state (cross-entropy)."""
    for _ in range(epochs):
        for s, a in data:
            p = probs(theta[s])
            for b in ACTIONS:
                theta[s][b] += lr * ((1.0 if b == a else 0.0) - p[b]) / len(data) * 20
    return theta


# ---------------------------------------------------------------- stage 3: DAgger

def dagger(theta, rounds=3, slip=0.2):
    """Play with the STUDENT (plus slips, to reach off-path states), label every state with the
    teacher's answer, add to the data, retrain."""
    data = demonstrations()
    added = 0
    for r in range(rounds):
        for i in range(50):
            _, visited = run(as_agent(theta), slip=slip, rng=random.Random(2000 + 100 * r + i))
            new = [(s, teacher(*s)) for s in visited]
            data += new
            added += len(new)
        theta = fit(new_policy(), data)
    return theta, added


# ---------------------------------------------------------------- stage 5: GRPO

def grpo(start, steps=300, G=8, lr=0.5, beta=0.04, explore=0.1, seed=0):
    """Group-relative policy optimization, as in train_grpo.py (one update per batch)."""
    rng = random.Random(seed)
    theta = {s: dict(v) for s, v in start.items()}
    ref = {s: dict(v) for s, v in start.items()}            # frozen copy: the KL reference
    for _ in range(steps):
        group = []
        for _ in range(G):
            debt, total, trail = 0, 0, []
            for day in range(DAYS):
                s = (day, debt)
                p = probs(theta[s])
                a = "ship" if rng.random() < p["ship"] else "refactor"
                if rng.random() < explore:
                    a = rng.choice(ACTIONS)
                r, debt = step(day, debt, a)
                total += r
                trail.append((s, a))
            group.append((total, trail))
        scores = [g for g, _ in group]
        mean, std = statistics.mean(scores), statistics.pstdev(scores)
        if std < 1e-9:
            continue                                          # all equal: no signal
        for score, trail in group:
            adv = (score - mean) / std                        # the advantage
            for s, a in trail:
                p, q = probs(theta[s]), probs(ref[s])
                kl = sum(p[c] * math.log(p[c] / q[c]) for c in ACTIONS)
                for b in ACTIONS:
                    g = adv * ((1.0 if b == a else 0.0) - p[b])          # push by advantage
                    g -= beta * p[b] * (math.log(p[b] / q[b]) - kl)       # KL leash
                    theta[s][b] += lr * g / G
    return theta


def drift(theta, ref):
    """Average KL between two policies over all states (0 = identical)."""
    total = 0.0
    for s in STATES:
        p, q = probs(theta[s]), probs(ref[s])
        total += sum(p[a] * math.log(p[a] / q[a]) for a in ACTIONS)
    return total / len(STATES)


def describe(choose):
    """The days on which a policy refactors, following its own path."""
    debt, plan = 0, []
    for day in range(DAYS):
        a = choose(day, debt)
        plan.append("R" if a == "refactor" else "s")
        _, debt = step(day, debt, a)
    return " ".join(plan)


# ---------------------------------------------------------------- the story

if __name__ == "__main__":
    results = {}

    print("STAGE 1: baselines")
    for name, agent in [("random", random_agent), ("greedy (always ship)", greedy_agent), ("teacher", teacher)]:
        results[name] = agent
        print(f"  {name:<22} score {evaluate(agent):6.2f}")
    print("  Greedy collapses: shipping every day causes incidents. That's the reward-hacking check:\n"
          "  a degenerate policy must score badly, or the environment is broken.")

    print("\nSTAGE 2: imitation (SFT) from 50 teacher games")
    data = demonstrations()
    sft = fit(new_policy(), data)
    results["SFT student"] = as_agent(sft)
    agree = statistics.mean(as_agent(sft)(*s) == teacher(*s) for s in set(s for s, _ in data))
    print(f"  {len(data)} examples; agrees with teacher on {agree:.0%} of the states it saw")
    print(f"  SFT student score {evaluate(as_agent(sft)):.2f}  (teacher {evaluate(teacher):.2f})")
    print(f"  teacher plan  {describe(teacher)}")
    print(f"  student plan  {describe(as_agent(sft))}")
    print("  The student copies the teacher on its path. It has never seen the states off that path.")

    print("\nSTAGE 3: DAgger")
    unseen = [s for s in STATES if s not in set(s for s, _ in data)]
    dag, added = dagger(sft)
    results["DAgger student"] = as_agent(dag)
    print(f"  {len(unseen)} of {len(STATES)} states never appeared in the teacher's games")
    print(f"  DAgger added {added} teacher-labeled examples from the student's own (slipped) games")
    print(f"  DAgger student score {evaluate(as_agent(dag)):.2f}  (clean world)")

    print("\nSTAGE 4: slip test (actions swapped at random)")
    print(f"  {'policy':<22}{'clean':>8}{'slip 0.1':>10}{'slip 0.3':>10}")
    for name in ["teacher", "SFT student", "DAgger student"]:
        a = results[name]
        print(f"  {name:<22}{evaluate(a):8.2f}{evaluate(a, 0.1):10.2f}{evaluate(a, 0.3):10.2f}")
    print("  Off the teacher's path, the SFT student is lost: it never saw those states, and this tiny\n"
          "  policy can't guess (it learns each state separately). DAgger taught it those states.\n"
          "  In your REAL project DAgger didn't help, because a language model generalizes from similar\n"
          "  states it did see. Either way, both students top out at the teacher's score: copying has a ceiling.")

    print("\nSTAGE 5: GRPO from the DAgger student (KL leash to it)")
    for s in [0, 1, 2]:
        t = grpo(dag, seed=s)
        print(f"  run {s}: score {evaluate(as_agent(t)):.2f}   drift from start (KL) {drift(t, dag):.3f}   "
              f"plan {describe(as_agent(t))}")
    rl = grpo(dag, seed=0)
    results["GRPO"] = as_agent(rl)
    print("  GRPO learned to refactor at the right time, so it ends the game with no leftover debt.\n"
          "  The teacher never did that, so no amount of copying could have found it.")

    print("\nSTAGE 6: results (best possible 7)")
    print(f"  {'policy':<22}{'clean':>8}{'slip 0.1':>10}")
    for name, a in results.items():
        print(f"  {name:<22}{evaluate(a):8.2f}{evaluate(a, 0.1):10.2f}")
