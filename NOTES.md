- Paired vs teacher (200 seeds): 2ep -0.66 ± 0.42 (better 87 / worse 72); GRPO -0.23 ± 0.51 (better 93 / worse 83).
  GRPO is statistically tied with the teacher and closed ~2/3 of the SFT gap.
  Students win more seeds but by small margins, and lose rarely but big (incident chains).
- Final summary: imitation lands slightly below a suboptimal teacher; GRPO at this scale recovers most of
  that gap; the teacher leaves ~30% headroom (slip 0.3: 11.81) that no learned agent has captured yet.

## Dec 8: DAgger

Setup
- Collected 2,500 on-policy states from the 2ep model with slip 0.1 (seeds 2000-2049),
  relabeled each with the heuristic. Disagreement: 5.9% (vs ~2% on the teacher's own path).
- Fine-tuned the 2ep adapter 1 more epoch on 5K original + 2.5K DAgger examples
  (938 steps, 88.6 min on Mac MPS, final loss ~0.001; one grad-norm spike at step ~260, recovered).

Results, 50 seeds
| agent     | clean        | slip 0.1     |
|-----------|--------------|--------------|
| heuristic | 8.55 ± 8.22  | 8.56 ± 9.24  |
| sft-2ep   | 9.30 ± 8.23  | 8.73 ± 8.82  |
| dagger    | 8.55 ± 8.43  | 9.04 ± 9.02  |

- Paired per-seed difference (dagger - 2ep): slip +0.31 ± 1.02 (17W/25L/8T), clean -1.05 ± 0.83.
  No significant difference. All three agents are statistically tied.
- DAgger's clean run matches the heuristic almost exactly (features 5.47/8.3/11.07/11.92 vs
  5.47/8.3/11.09/11.95): it became a closer imitation of the teacher.

Follow-up: heuristic at slip 0.3 = 10.79 ± 7.02 (16.16 features, 1.02 incidents)
- Random actions make the teacher BETTER. They are mostly maintenance (tests, refactor, rest),
  which lowers debt and prevents incidents. The heuristic over-ships.
- So slip can't measure recovery in this env (noise helps), which is why DAgger showed nothing.

Takeaways
- The student has reached the teacher. Imitation is capped by the teacher, and this teacher is suboptimal.
- Only reward can find the better policy -> next experiment is GRPO.
- Bar for GRPO: beat 10.79, not just 8.55.
- Resume: change "~70% of teacher's score" to "matched the teacher

## 2026-12-05 — SFT, 2 epochs: closing the refactor gap

**Question:** does a second pass over the same data teach the rare refactor action and cut incidents?
**Setup:** same 5,000 examples and settings as the 1-epoch run, 2 epochs. About 2.5 hours on MPS.
**Command:** `python -m latent_debt.finetune.train_sft --epochs 2 --out checkpoints/sft-qwen2.5-0.5b-2ep`

**Results (seeds 0-9):**

| | 1 epoch | 2 epochs | Heuristic (teacher) |
|---|---|---|---|
| Score | 6.38 ± 7.36 | **8.22 ± 5.34** | 9.28 ± 5.27 |
| Features | 14.52 | 14.78 | 15.50 |
| Incidents | 1.9 | **1.5** | 1.4 |
| Same action as the teacher | 87% (436/500) | **98% (491/500)** | 100% |
| Refactors | 3 | **23** | 21 |
| Wasted alert fixes | 0 of 93 | 0 of 92 | 0 |

- Matched the teacher's score exactly on 5 of 10 seeds (identical decisions for all 50 days), and beat it on seed 1 (18.28 vs 12.1).
- **Diagnosis confirmed:** after 1 epoch, 58 of 64 disagreements (91%) were missed refactors (the teacher would refactor; the model shipped or wrote tests). After 2 epochs, only 9 disagreements remained.

**Insight:** along the 1-epoch model's own path, the teacher would have refactored 58 times, vs 21 times in the teacher's own games. Because the model didn't refactor, tickets kept climbing and created more situations where refactoring was right. Imitation mistakes push the model into situations the teacher rarely faces, and errors compound. This is the classic limitation of imitation learning.

**What I think it means:** the second epoch closed most of the gap. The model reaches about 89% of the teacher's score. Imitation is near its limit; going past the teacher needs learning from rewards.
**Next:** RL (GRPO) starting from this checkpoint, to try to beat the teacher.




## 2026-12-02 — First fine-tune: SFT of Qwen2.5-0.5B on the heuristic (LoRA, Mac M5)

**Question:** can a small model learn from examples what no prompt could teach a bigger one?
**Setup:** 5,000 examples (100 episodes, seeds 1000+, no overlap with test seeds 0-9) of today's observation -> heuristic action. LoRA r=16, 1 epoch, lr 2e-4, batch 8. 625 steps, 75 min on MPS.
**Commands:**
- `python -m latent_debt.finetune.make_sft_data --seeds 100`
- `python -m latent_debt.finetune.train_sft`
- `python -m latent_debt.run --agent hf --adapter checkpoints/sft-qwen2.5-0.5b --seeds 10 --out results_mac`
**Training:** loss 0.33 -> 0.02, token accuracy 88% -> 99%.

**Results (seeds 0-9, all agents on the same worlds):**

| Agent | Score | Features | Incidents |
|---|---|---|---|
| Greedy | -29.62 | 4.05 | 10.1 |
| Qwen 0.5B, untrained | 0.00 | 0.00 | 0 |
| Random | 4.84 | 8.64 | 0.2 |
| Prompted 3B, best (v2, Mac) | 5.01 | 5.01 | 0 |
| **Qwen 0.5B, fine-tuned** | **6.38 ± 7.36** | **14.52** | 1.9 |
| Heuristic (teacher) | 9.28 ± 5.27 | 15.50 | 1.4 |

**Behavior check:**
- Wasted alert fixes: 0 of 93 (prompted models: 62-72%).
- Shipping schedule matches the teacher almost exactly: 7.0 / 4.2 / 4.8 / 3.0 / 7.1 per 10-day block vs 7.0 / 4.2 / 4.6 / 3.5 / 6.9.
- The untrained 0.5B chose "hire" on all 500 days (470 unaffordable).
- **Gap:** only 3 refactors vs about 28 expected. Refactor is just 6% of the training data and was mostly not learned, which likely explains the extra incidents (1.9 vs 1.4).

**What I think it means:** a 0.5B model trained on 5,000 examples learns the state tracking and shipping rhythm that no prompt taught a 6x larger model. It recovers about 70% of the teacher's score. Score differences at 10 seeds are noisy (±7), but the behavior differences are large. Rare actions are the weak spot of imitation.
**Next:** (1) fix the refactor gap with 2 epochs or by weighting rare actions; (2) RL (GRPO) starting from this model, to try to beat the teacher.



## 2026-12-02 — Replication on Mac (M5), all 4 prompt versions, 10 seeds each

**Why:** check which Windows findings hold on different hardware.
**Setup:** same code and settings, run on a Mac M5 (about 1.6 min per episode vs about 10 min on a Windows CPU). Results in `results_mac/`.
**Baselines:** identical to Windows (greedy -26.03, random 3.98, heuristic 9.03), so the environment is fully deterministic.

| | Windows | Mac |
|---|---|---|
| v1: wasted alert fixes | 153 of 232 (66%) | 142 of 228 (62%) |
| Named hints: fix_alert total | 280 | 279 |
| Named hints: features shipped | 1.30 | 0.08 |
| Facts (no names): fix_alert total | 83 | 48 |
| v2: score / incidents | -1.04 / 1.8 | 5.01 / 0 |
| Best LLM score (heuristic is 9.03) | 3.63 (v1) | 5.01 (v2) |

**Replicated:** the model wastes about 2/3 of its alert fixes. Named hints drive fix_alert to about 280 on both machines, with about 70% wasted and shipping near zero. Removing action names cuts fix_alert by 70% (Windows) and 83% (Mac). Unaffordable hiring stays high. No LLM version beats the heuristic.
**Did not replicate:** "v2 makes the model reckless." On the Mac, v2 had 0 incidents and was the best LLM version. The v1 vs v2 score ranking flipped.
**What I think it means:** behavior patterns (what the model chooses and why) are robust across machines. Score differences between prompt versions at 10 seeds are not. Future comparisons need 20+ seeds, or should focus on behavior metrics.
**Note:** a few seeds took 28-49 min because the Mac went to sleep. Results unaffected.


## 2026-12-02 — Replication on Mac (M5), all 4 prompt versions, 10 seeds each
Why: check which Windows findings hold on different hardware.
Baselines: identical to Windows (deterministic environment).
Replicated: v1 wastes about 2/3 of alert fixes (66% Windows, 62% Mac). Named hints drive fix_alert to about 280 on both machines (280 vs 279), with about 70% wasted and shipping near zero. Facts without names cut fix_alert by 70% (Windows) and 83% (Mac). Unaffordable hiring stays high. No LLM version beats the heuristic (9.03).
Did not replicate: v2 being "reckless." Windows v2: score −1.04, 1.8 incidents. Mac v2: score 5.01, 0 incidents. The score ranking of v1 vs v2 flipped.
What I think it means: behavioral patterns (what the model chooses and why) are robust. Score differences between prompt versions at 10 seeds are not. Future comparisons need 20+ seeds, or should focus on behavior metrics.
Note: seeds 7–8 of some runs took 28–49 min because the Mac went to sleep. Results unaffected.


1. State, actions and reward in latent-debt

State: everything that's true about the world. In latent-debt that's the day, features shipped, team size, fatigue and budget. It also includes things the agent can't see:

the test debt and ops debt for each of the 3 components
the hidden faults, each with the day it's due to go off
new hires still ramping up

Observation: what the agent actually gets to see. The day and days left, features shipped, team size, fatigue, budget, open alerts, customer tickets (with random noise added), and incident count. It only gets a debt readout on a day it spends investigating or escalating.

So the agent never sees the debt or the faults directly. It has to guess at them from symptoms: lots of tickets for database probably means the database has debt. The RL term for this is a partially observable environment (a POMDP). The course's examples, like a game where you see the whole board, are fully observable. Yours is harder on purpose, because real work is like this: you never see technical debt directly, only its symptoms.

Actions: 8 choices, one per day: ship_feature, write_tests, fix_alert, refactor, hire, rest_team, investigate and escalate_to_human.

Reward: 0 on every day except the last. On day 50 the agent gets one number:

features shipped × reliability − 3 per incident − 0.5 per escalation

2. Why a reward only at the end is harder to learn from

Picture the agent finishing an episode with a score of −10. It made 50 decisions. Which ones caused the bad score?

Maybe a ship_feature on day 5 planted a fault that went off on day 31. The agent didn't get a −3 on day 5. It just gets one bad number on day 50, with no clue that day 5 was the mistake. This is called the credit assignment problem: figuring out which earlier actions deserve the credit or blame for a later result.

That makes learning slow, for two reasons:

The signal is weak. One number has to be shared out across 50 decisions, so the agent needs many episodes before patterns show up.
The signal is noisy. The same choices can score differently depending on the random seed, so a single episode can mislead.

The trap that makes your environment interesting: suppose you made rewards frequent, say +1 every time a feature ships. Learning gets easier, but the agent learns the wrong thing. It would learn to ship every day, which is exactly your greedy agent, which scores −26. Frequent rewards that measure the wrong thing teach bad habits. That's why latent-debt uses a sparse reward, and it's a good point to bring up in interviews.

3. What exploration means in latent-debt

Exploitation is doing what you already think works best. Exploration is trying something else to find out whether it's better.

Early in training, an agent notices that ship_feature is the only action that ever adds points. If it only exploits, it ships every day, never learns why scores collapse, and gets stuck being the greedy agent.

To get better, it has to explore: try refactor or fix_alert on days when shipping looks better, even though they give no immediate points. Only after many episodes like that can it discover that maintenance on day 10 prevents an incident on day 35.

A bonus point: latent-debt has an action that's literally about gathering information: investigate. It costs a day and gives no points, but shows the hidden debt. The agent has to learn when it's worth giving up a day to see more clearly. That's a real research question in itself.

State vs observation: "The agent sees symptoms like alerts and tickets, never the debt itself, so it's partially observable."
Sparse reward: "One score at the end, so the agent has to figure out which of 50 decisions mattered. That's the credit assignment problem."
Exploration: "To learn that maintenance pays off, the agent has to try actions that give nothing now and only pay off weeks later."
**Setup:** random, greedy (always `ship_feature`) and heuristic agents, 100 seeds, 50 days, default config.
**Command:** `python -m latent_debt.run --agent all --seeds 1`
**Result:**
It works. Even with one episode, you can already see the pattern your environment was built to catch:

	Day 10	Day 20	Day 30	Day 40	Day 50	Score
LLM (3b), 1 seed	3.4	7.1	11.1	9.5	3.5	−10.4
Greedy, 100 seeds	7.2	11.3	14.4	13.0	5.4	−26.0
Heuristic, 100 seeds	5.5	8.3	11.0	12.4	15.4	+9.0



## 2026-11-26 — Why the LLM wastes alert fixes (reading its reasoning)

**Question:** why does qwen2.5:3b choose fix_alert when no alerts are open?
**Setup:** read the reasoning in 5 transcript replies on days it chose fix_alert, from `results/llm-qwen2.5-3b.json`.
**Result:** three separate failure modes:
1. **Inverted scale.** It treats the lowest code-health score as the worst ("frontend has the lowest score ... most problematic"), but the readout says 0 = clean, 2 = very bad.
2. **The word "fix" pulls it to the wrong action.** It reasons "focus on the database" and then picks fix_alert, which can't target a component and does nothing with no open alerts. refactor and write_tests are the right tools.
3. **Stale or wrong information.** It cites a code-health readout days after the investigation that produced it, treats customer tickets like alerts, and once called database alerts "critical" (need to check whether any were open).
**What I think it means:** the failure isn't caution. It's misunderstanding what the tools do and losing track of the current state.
**Next:** prompt v2 with clearer action descriptions ("fix_alert does nothing with no open alerts", "higher = worse health"). Change only that, rerun 10 seeds, and compare wasted fixes and score.

## 2026-11-26 — Replay analysis: what the LLM saw when it acted

**Question:** were the LLM's fix_alert days wasted, and did it act on what it investigated?
**Setup:** replayed every saved episode with the recorded actions (the environment is deterministic) to rebuild each observation.
**Command:** `python -m latent_debt.analyze results/llm-qwen2.5-3b.json results/heuristic.json`
**Result:**

| | LLM (qwen2.5:3b, 10 seeds) | Heuristic (100 seeds) |
|---|---|---|
| Score | 3.63 | 9.03 |
| fix_alert with no open alerts | 153 of 232 (66%) | 0 of 774 |
| Investigations followed by a concrete action | 66 of 140 (47%) | never investigates |
| Ships per episode, days 0-9 | 1.5 | 7.0 |
| Ships per episode, days 40-49 | 1.8 | 6.9 |

**What surprised me:** 31% of all the LLM's days went to fixing alerts that weren't there.
**What I think it means:** the heuristic ships early, eases off while faults come due, and pushes at the end because late faults can't go off before day 50. The LLM's shipping is flat, so it never uses the deadline.
**Reproducibility:** my baseline numbers match the original run to the decimal on a different machine (Windows).

## 2026-11-26 — First LLM baseline (10 seeds)

**Question:** how does a small LLM do out of the box?
**Setup:** qwen2.5:3b via Ollama on CPU, 10 seeds, history 4 days, max 120 tokens per reply, temperature 0.2. About 10 minutes per episode.
**Command:** `python -m latent_debt.run --agent llm --seeds 10`
**Result:**

| Agent | Score | Features | Incidents |
|---|---|---|---|
| Greedy | -26.03 ± 9.24 | 5.38 | 9.16 |
| Random | 3.98 ± 4.74 | 8.14 | 0.31 |
| **LLM (qwen2.5:3b)** | **3.63 ± 5.1** | **4.38** | **0.2** |
| Heuristic | 9.03 ± 7.28 | 15.38 | 1.47 |

Action mix: fix_alert 46%, investigate 28%, ship_feature 14%, refactor 7%, other 5%. 3 of 10 episodes shipped nothing (scores 0, 0, -0.5).
**Checked:** 500 of 500 replies had a clear ACTION line, so this isn't a parsing artifact.
**What surprised me:** I expected it to act like greedy. Instead it almost never caused incidents but barely shipped. It scores like random, for a different reason.

## 2026-11-25 — First LLM run (1 seed, old settings)

**Setup:** qwen2.5:3b, seed 0, history 10 days, no reply cap.
**Result:** score -10.4, 4 incidents, features 3.4 / 7.1 / 11.1 / 9.5 / 3.5 at days 10-50. Same rise-and-collapse shape as greedy.
**Note:** with the new settings (history 4, cap 120), seed 0 scored +8.69 with 0 incidents. Same world, very different behavior, so settings matter. One seed proves nothing. Possible experiment: does more history help or hurt?

## 2026-11-25 — RL concepts applied to latent-debt (Hugging Face Deep RL Course, Unit 1)

- **State vs observation:** the true state includes hidden debt per component and the live faults with their due dates. The agent only sees symptoms (alerts, customer tickets, incidents), plus a debt readout the day after it investigates. So the environment is partially observable (a POMDP).
- **Actions:** 8 discrete choices, one per day. **Reward:** 0 every day, then one score at day 50.
- **Sparse reward and credit assignment:** with one score at the end, the agent has to work out which of its 50 decisions mattered. A shortcut on day 5 can cause an incident on day 31, and the reward never says so. A frequent reward like +1 per feature would be easier to learn from but would teach greedy behavior, which is why I kept it sparse.
- **Exploration:** to learn that maintenance pays off, the agent has to try actions that give nothing now (refactor, write_tests) and only pay off weeks later. `investigate` is a direct information-gathering action: it gives up a day to see the hidden state.


## 2026-11-30 — Prompt v2: clearer action descriptions (qwen2.5:3b, 10 seeds)
Question: does describing exactly what each action does fix the three failure modes?
Command: python -m latent_debt.run --agent llm --seeds 10 --prompt v2, then analyze on v1 vs v2.
Result: score 3.63 → −1.04 (not statistically reliable at n=10, std about 7). Features 4.4 → 6.2, incidents 0.2 → 1.8. Wasted alert fixes 66% → 72%, despite the explicit warning. Ships 14% → 33% of days, hires 14 → 53 (about 2 per episode beyond budget). Refactor 33 → 28, write_tests 5 → 0. Shipping peaked in days 10–39, so faults came due within the episode.
What I think it means: the failure isn't unclear instructions. The model doesn't check the current state before acting, and doesn't reason about when consequences land. Clearer descriptions only shifted which mistakes it makes.
Next options: (1) a stronger model (qwen2.5:7b) to see if this is a size limit; (2) put valid actions in the observation, e.g. "fix_alert: no effect today (0 open alerts)"; (3) RL training, the real test of whether it can learn timing.

## 2026-11-30 — Prompt v2 + state hints (qwen2.5:3b, 10 seeds)
Question: if the observation says plainly which actions have no effect today, does the model stop wasting days?
Command: python -m latent_debt.run --agent llm --seeds 10 --prompt v2 --hints
Result: score −0.24 ± 2.36, features 1.3, incidents 0.4; 6 of 10 episodes scored 0. fix_alert rose to 280 (56% of days), and 188 of those (67%) happened on days the observation said "NO EFFECT." 30 of 45 hires happened on days marked "NO EFFECT (not enough budget)." Shipping fell 164 → 25, with zero ships in days 10–19.
What I think it means: the model doesn't use explicit state information. The hints may even have made things worse by naming those actions every day. Hypothesis: the actions named in the observation get chosen more, regardless of what the text says about them.
Across 3 versions: changing the prompt only moves the model between two failures, freezing (v1, hints) and reckless shipping (v2). None gets close to the heuristic's 9.0.
Next: test the naming hypothesis (hints that mention all actions, or none). Then move to RL training, since prompting isn't fixing this.

## 2026-12-01 — Naming test: same facts, no action names (qwen2.5:3b, prompt v2, 10 seeds)
Question: does naming an action in the observation make the model pick it?
Command: python -m latent_debt.run --agent llm --seeds 10 --prompt v2 --hints facts
Result: score 2.32 ± 4.11 (vs −0.24 with named hints), features 2.97 (vs 1.30), incidents 0.2. fix_alert 280 → 83 (−70%); wasted alert fixes 188 → 39. But hire stayed high (45 → 51), with 86% unaffordable, even though the line said "not affordable." Refactor 48 → 128, write_tests 0 → 48, investigate 91 → 136, ship 25 → 46.
What I think it means: mentioning an action or its topic pulls the model toward it, and qualifiers like "NO EFFECT" or "not affordable" are mostly ignored. Removing a name redirects the avoidance instead of fixing it: the model still won't take the risk of shipping.
Summary of 5 versions: prompting changes which actions the model picks, but none gets it to balance shipping against delayed risk. Best LLM score 3.63; heuristic 9.03.
Next: stop prompt experiments. Move to fine-tuning.
