# Scheduling LLM Agents by Re-Predicting Remaining Work at Every Step

Jonathan Ding and Alex Zhang

CSE 592 final project report

## Abstract

An LLM agent finishes a task in several steps, and many such tasks share one LLM server. The usual rule, first come first served, makes short tasks wait behind long ones. Running the task with the least work left would avoid this, but a task's remaining work is unknown while it runs. Our scheduler estimates it and keeps the estimate fresh: after every step, a LightGBM gradient-boosted tree model reads 11 features of the task so far and re-predicts the model time the task still needs, and the server runs the waiting task with the least predicted time left. We replay conversations from NVIDIA's Nemotron-SFT-Agentic-v2 dataset in a simulated server that runs 8 steps at once. When tasks arrive at 95% of the rate the server can sustain, mean task time is 284.2 simulated seconds, against 377.9 for first come first served (24.8% ± 9.4 less, where ± gives a 95% confidence interval). It is 6.1% ± 2.1 less than our implementation of the Agentix rule (rank by work already received), 5.5% ± 2.7 less than a stand-in for SSJF (rank by the length of the next reply) that is given the true lengths, and 7.8% above an oracle that knows the future. When the server caches the conversation it has already read, the lead over the SSJF stand-in falls to 2.5% ± 1.8. The scheduler loses to the SSJF stand-in on customer-service tasks, and it is slower than first come first served on a task type absent from its training data.

## 1. Introduction

A large language model (LLM) agent rarely answers in one shot. It writes a reply, often calls a tool such as a web search, waits for the result, and continues until the job is done. We call one whole agent conversation, from the first user request to the last model reply, a task, and we call each model reply within it a step. Many tasks share one LLM server. The server can run only a fixed number of steps at the same time, each in a place we call a slot, and the other ready steps wait in a queue.

The order in which waiting steps run decides how long users wait. The usual default is first come first served (FCFS), which gives a free slot to the step that has been ready longest. Under FCFS a short task can sit behind several long ones. Queueing theory gives a better rule: run the job with the least work left [1]. The difficulty is that an agent task's remaining work, meaning how many more steps it will take and how long each will be, is unknown while the task runs.

Two published schedulers approach this problem from opposite sides. SSJF [2] predicts the length of one reply, once, when the request arrives, and knows nothing about the task that reply belongs to. Agentix [3] schedules whole tasks but predicts nothing, and ranks a task by the work it has already received.

Our scheduler takes the whole task as its unit, predicts, and refreshes the prediction. Each finished step reveals information that was not available at the start, such as how many tools the task has called and how large the last tool result was. After every step, a small gradient-boosted tree model reads 11 such features and re-predicts the model time the task still needs. The server then runs the waiting step whose task has the least predicted time left.

We test the scheduler in a simulator that replays recorded agent conversations. No real server was measured, and all times are simulated seconds. Server load is the rate at which tasks arrive as a fraction of the rate the server could sustain. At 95% server load, on a mix of task types that matches the full dataset, our scheduler takes 24.8% ± 9.4 less mean time per task than FCFS (the range is a 95% confidence interval) and about 6% less than our versions of the two prior schedulers. It stays 7.8% above an oracle, a scheduler that reads each task's true remaining work from the recording.

The scheduler also fails in identifiable cases, which Section 7 analyzes. We begin with a three-task example that shows why the order matters and what a refreshed estimate changes.

## 2. A worked example

The numbers in this section are illustrative and do not come from the dataset. The server has one slot, three tasks arrive together at time 0, tool results return instantly, and a running step is never interrupted. Ties go to the step that became ready earlier, then to alphabetical order. Each task has two steps: task A needs 2 seconds of model time and then 9, task B needs 6 and then 9, and task C needs 1 and then 3. A task's time is the moment its second step finishes, and schedulers are compared by the mean over the three tasks. Figure 1 draws every schedule discussed below.

![Figure 1](figures/fig1.png)

**Figure 1.** The worked example (illustrative numbers, one slot). Each row is the order in which one scheduler runs the six steps, with the mean task time at the right. A1 is the first step of task A, and the unlabeled 1-second segment is C1.

FCFS runs the first steps in the order A, B, C, ending at 2, 8, and 9 seconds, and then the second steps in the same order, ending at 18, 27, and 30. The mean task time is (18 + 27 + 30) / 3 = 25.0 s, and the 4-second task C finishes last.

The two prior ideas both improve on this. A scheduler in the style of Agentix, which we call Agentix-style, runs the task that has received the least model time so far. Untouched tasks rank first, so all three first steps run before any second step. Then A has received 2 seconds, B 6, and C 1, so the second steps run in the order C, A, B, and the mean is 21.0 s. The rule cannot tell that A, having received little, still has a lot left. SSJF with exact knowledge of each step's length always runs the shortest waiting step. C finishes at 6, but B's 6-second first step then runs before A's 9-second second step, although A as a whole has less left than B. The mean is 19.0 s.

Now suppose a predictor estimates each task's total work at the start: 3 seconds for A, 15 for B, and 4 for C. The estimate for A is wrong, because A looks short and is not. A scheduler that predicts once ranks every step by these numbers. It runs both steps of A first, then C, then B, a mean of 18.7 s. The wrong estimate is acted on twice. Subtracting the work A has received does not repair this, because 3 - 2 = 1 is still the lowest number in the queue.

Our scheduler starts from the same wrong estimates, so it also runs A's first step. At time 2 it predicts again. Having seen A's first step, it now estimates 9 seconds left for A, so C, at 4, is the lowest. C finishes at 6 instead of 15, then A runs before B, and the mean is 17.0 s. An oracle that knows the true remaining work reaches 16.3 s. The example makes the refreshed estimate exact, and Section 6 measures how much of the benefit survives with an imperfect predictor.

## 3. Background and related work

An LLM server handles a step in two phases. It reads the conversation so far, whose length is counted in context tokens, and then writes a reply, whose length is counted in output tokens. Some servers keep a prefix cache, which stores the part of a conversation already read, so that a later step of the same task is charged reading time only for the new part.

The rule "run the job with the least work left" is called shortest remaining processing time (SRPT). Schrage proved that SRPT minimizes the mean time jobs spend in the system when there is one server, a running job can be interrupted at any moment, and each job's remaining work is known exactly [1]. None of these conditions holds in our setting, so we claim no optimality.

One line of work predicts the work of single requests. SSJF (speculative shortest job first) [2] trains a small BERT model to predict a request's reply length from its prompt, once, when the request arrives, and runs the request with the shortest predicted reply first. Zheng et al. [4] have the LLM estimate its own reply length, and Fu et al. [5] train a small model to rank requests by length without predicting the lengths. All three share a limit for agent workloads: the unit is one model call. The estimate says nothing about how many more steps the task will take, and it omits the time to reread a context that grows with every step.

A prediction can also be refreshed as work proceeds. TRAIL [6] predicts the remaining length of a reply and updates the prediction after every generated token, using internal embeddings of the serving model. It refreshes within one reply. Ours refreshes between the steps of a multi-step task, uses features visible from outside the model, and predicts the time left over all remaining steps.

A separate line of work schedules whole agent tasks. Agentix [3] gives each model call a priority equal to the total model time its program has already received, and programs that have received less go first. It also interrupts long calls and promotes programs that have waited too long, and it is deliberately free of prediction. Its limit is that work already done is a useful signal only if tasks that have done more also have more left. Section 6.2 finds that this does not hold on our data. Our scheduler keeps the task as the unit, as Agentix does, and predicts, as the single-request systems do.

Two further lines are close to ours. Mitzenmacher [7] analyzes queues that rank jobs by predicted sizes, including the rule that subtracts the service a job has received from one prediction made on arrival, and measures what wrong predictions cost. Our predict once, count down ablation (Section 4.4) is that rule without interruption. Among schedulers for applications made of several LLM calls, Parrot [8] has the application tell the server how its calls depend on each other, and LLMSched [9] describes an application as a graph of stages and learns uncertain stage durations with a Bayesian network. LLMSched is the nearest of these to ours, and we did not compare against it. Our predictor needs only the conversation so far, not a description of the task's structure.

## 4. Method

### 4.1 Data and prediction target

Our data is NVIDIA's Nemotron-SFT-Agentic-v2 [10], a set of 991,900 synthetic agent conversations of three types: 707,052 tool calling, 278,880 customer service, and 5,968 search. We take the first 12,000 rows of each type (all 5,968 for search), keep only complete tasks, and split them into 80% for training, 10% for validation, and 10% for testing, so that conversations sharing an opening context stay in one split. Every step of every task yields one prediction example, 141,258 of them in training. The test split holds 2,769 tasks (953 tool calling, 1,198 customer service, and 618 search).

The LLM service time of a step is the model time the step needs: its context tokens divided by the server's reading speed, plus its output tokens divided by the writing speed. A task's remaining work is the total LLM service time of its current step and all its later steps, and this is what the predictor estimates before every step. Time spent waiting for tools is not part of it, because a waiting task holds no slot. The dataset has no timings, so we compute it from recorded token counts and the speeds in Section 5.1.

### 4.2 Features and model

The predictor reads 11 features, all computed from the messages that precede the step being predicted. Three describe position in the task: steps since the last user message, steps in the task, and messages so far. Five describe tool use: tool calls since the last user message, tool calls in the task, the name of the tool whose result arrived most recently, the size of that result, and whether the last reply repeated an earlier tool call. Three count tokens: in the whole conversation so far, in the model's replies so far, and in the last reply. No feature reads the text of the request and none names the task type, although the tool name can reveal it.

The model is a set of gradient-boosted regression trees trained with LightGBM [11], which we call the trees. They are fitted to the logarithm of one plus the remaining work with a Huber loss, and training stops early when the validation split stops improving (learning rate 0.05, at most 3,000 trees of up to 63 leaves). Trees suit a few tabular features of mixed types, and they are cheap enough to consult before every step: one prediction takes 0.03 to 0.05 ms on one CPU thread, not counting the time to compute the features.

### 4.3 Scheduler loop

A step becomes ready when its task arrives, when a tool result returns, or when a follow-up user message arrives. At that moment the scheduler computes the 11 features, asks the trees for the task's remaining work, and places the step in the queue with that number as its rank. Whenever a slot is free, the waiting step with the lowest rank starts, and ties go to the step that became ready first. A running step is never interrupted. When a step ends, its task gives up the slot, and the task's next step must compete again with a new prediction.

### 4.4 Simpler alternatives

Each part of this design could be replaced by something simpler, and we test each replacement. Ranking by work already done, as Agentix does, needs no predictor, and predicting only the next reply, as SSJF does, needs no knowledge of the task. Both are baselines in Section 5.2. Three ablations remove one part of our method each. Predict once ranks every step of a task by the trees' prediction made before the task's first step. Predict once, count down subtracts from that prediction the LLM service time the task has received since. Average by step re-predicts at every step from the step number alone, as the mean, taken on the log scale, of the remaining work of training tasks at that step. In the other direction, ours plus text adds 64 features of the current user request: TF-IDF weights of its words and word pairs, reduced by a truncated SVD.

## 5. Evaluation setup

### 5.1 Simulator and its assumptions

The simulator replays recorded test tasks, and every scheduler sees the same tasks, arrival times, and tool delays, so each comparison is paired: any difference within a trial comes from the order of steps alone. The simulated server has 8 slots. It reads context at 275 tokens per second and writes at 15 tokens per second, speeds we measured for the Qwen2.5-1.5B-Instruct model on one Tesla P100 GPU serving 8 requests at once without a serving engine. The dataset records no tool timings, so tool waits are assumed: each tool result takes a delay drawn from a lognormal distribution with median 1 s and sigma 1, and a user's follow-up message arrives with no delay. The prefix cache is off in the main results, as it was when the speeds were measured. Rereading costs most in this setting, which favors a scheduler that counts reading time, so Section 7.4 turns the cache on and assumes it never forgets. Prediction time is charged as a delay before a step joins the queue, at the measured time per prediction.

Each trial replays 500 test tasks: 356 tool calling, 141 customer service, and 3 search. These counts match the shares of the full dataset, so we call this the real mix. We run 20 trials at each load. Server load is computed as the task arrival rate times the mean LLM service time per task, divided by the number of slots. We use loads of 80%, 90%, and 95% with Poisson arrivals, plus a setting called all at once, in which all 500 tasks arrive at time 0.

### 5.2 Schedulers compared

Table 1 lists the ten schedulers. The ablations were defined in Section 4.4, and this section defines the baselines.

Agentix-style is our implementation of the Agentix rule [3]: it ranks a waiting step by the total LLM service time its task has already received, least first, in 8 levels whose cutoffs double. We tuned the first cutoff on validation tasks separately for every setting. It is 32 s for the real mix and for tool-calling tasks alone, 256 s for customer-service tasks, and 0.5 s for search tasks. It has no preemption and no anti-starvation rule, so it is our reading of the rule and not the authors' system. SSJF [2] needs a trained reply-length predictor, which we did not build, so we use two stand-ins. The SSJF stand-in with true lengths ranks each waiting step by its recorded reply length. We expect it to be at least as good as a trained SSJF, but this is not guaranteed. The SSJF stand-in with synthetic errors multiplies that length by lognormal noise with sigma 1.0, an error level we assumed, and it is slower than the first stand-in at every load (Table 2). The oracle is a reference for a perfect predictor, not a global optimum: it ignores tool waits.

### 5.3 Metrics

Task time is the time from a task's arrival to the end of its last step, including waits in the queue and for tools. Mean task time is our main metric. Two tail metrics check that a low mean is not paid for by a few very slow tasks: the 95th percentile (p95) of task time, and p95 slowdown, the 95th percentile, over tasks, of each task's time divided by the time it would take alone.

**Table 1.** The schedulers compared. Every scheduler starts the waiting step with the lowest rank when a slot is free, and none interrupts a running step.

| Scheduler | Ranks a waiting step by | What it needs to know | Rank changes |
|---|---|---|---|
| First come first served (FCFS) | Time the step became ready | Nothing | Never |
| Agentix-style | Service time the task has received (8 levels) | Past service of the task | Each step |
| SSJF stand-in, true lengths | Recorded length of this step's reply | That reply's length in advance | Each step |
| SSJF stand-in, synthetic errors | That length times a random error | The same, with error | Each step |
| Predict once | Trees' prediction before the first step | 11 features at the start | Never |
| Predict once, count down | First prediction minus service received | The same, plus past service | Each step |
| Average by step | Mean remaining work at this step number | The step number | Each step |
| **Ours** | Trees' prediction of remaining work | 11 features of the task so far | Each step |
| Ours plus text | The same, with request text | 11 features plus 64 text features | Each step |
| Oracle | True remaining work | The recorded future | Each step |

When we write that ours takes "X% ± y less time" than a rival, X is the mean per-trial difference in mean task time, as a percentage of the rival's mean, and y is the half-width of a 95% Student t confidence interval on that paired difference over the 20 trials. A tie is a difference whose range includes zero.

We also measure how well each scheduler orders the queue. Kendall tau-b is a score from -1 to +1 for how well two orderings of the same items agree: +1 means the same order, 0 no relation, and -1 the reverse order. The ranking score of a scheduler is the Kendall tau-b between the order it gives the tasks waiting for a slot and their order by true remaining work. The waiting queues are taken from an FCFS run of the same trial, at every 20th scheduling choice, so every scheduler is scored on the same queues.

## 6. Results

### 6.1 Re-predicting shortens task time

Figure 2 shows mean task time for the real mix. At 95% load ours takes 284.2 s, less than every baseline and ablation, and the oracle takes 263.6 s. Table 2 gives the paired gains at every load.

![Figure 2](figures/fig3.png)

**Figure 2.** Mean task time in simulated seconds (real mix, no prefix cache, 20 trials of 500 tasks); lower is better. Left: all tasks arrive at time 0. Right: 95% load. Bars are sorted by the 95% load panel, and the hatched bar is the oracle. Ranges are reported for paired differences (Table 2).

The gains grow with load, as expected, because the order of steps matters only when steps have to wait. At 80% load the whole range from FCFS (255.7 s) to the oracle (230.1 s) is about 10%, and ours leads Agentix-style by only 1.9% ± 0.6. All at once the lead is 23.1% ± 0.4.

A scheduler that favors short tasks could lower the mean by starving long ones, but the tail metrics show little sign of that. At 95% load the p95 task time of ours is 1,025.5 s, against 1,131.8 s for FCFS and 1,109.3 s for the SSJF stand-in with true lengths, and its p95 slowdown is 2.24, against 6.16 and 2.60. Ours is not best on the tail everywhere: all at once, the SSJF stand-in has the lower p95 slowdown (71.42 against 77.78).

**Table 2.** Percent less mean task time with ours than with each rival (real mix, no prefix cache, 20 paired trials, ± half-width of the 95% range). The SSJF columns are the two stand-ins. The last column, how far ours is above the oracle, is a plain ratio of means.

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, synth. errors | Predict once | Predict once, count down | Above oracle |
|---|---|---|---|---|---|---|---|
| 80% | 8.2% ± 2.7 | 1.9% ± 0.6 | 1.9% ± 1.0 | 3.8% ± 1.6 | 4.3% ± 1.9 | 6.7% ± 2.6 | 2.0% |
| 90% | 18.7% ± 5.2 | 4.4% ± 1.4 | 4.2% ± 1.4 | 7.8% ± 2.5 | 7.8% ± 2.3 | 10.8% ± 2.9 | 5.4% |
| 95% | 24.8% ± 9.4 | 6.1% ± 2.1 | 5.5% ± 2.7 | 9.9% ± 4.1 | 13.3% ± 6.8 | 16.8% ± 6.5 | 7.8% |
| All at once | 28.1% ± 0.7 | 23.1% ± 0.4 | 18.0% ± 1.5 | 22.2% ± 1.2 | 25.0% ± 2.0 | 25.1% ± 2.1 | 35.9% |

### 6.2 Why it works: the queue is ordered better

The gain in task time is consistent with a better ordered queue. Figure 3a shows the ranking score at 95% load: 0.40 for ours, against 0.14 for Agentix-style, the best of the baselines and ablations, and -0.03 for predict once, count down. The score of ours is 0.40 to 0.41 at every load, still far from the oracle's 1.0.

![Figure 3](figures/fig4.png)

**Figure 3.** (a) Ranking score among waiting tasks at 95% load (real mix, no prefix cache). The oracle scores 1 and is not drawn. (b) Mean number of steps a task still has left against the steps it has done, by task type.

Figure 3b explains the weak score of Agentix-style on this data. Its rule favors tasks that have done little, which is the right choice only if tasks that have done more also have more left. We measure this with the Spearman rank correlation between steps done and steps left, which runs from -1 to +1 and is positive when the two rise together. It is -0.06 for tool-calling tasks, -0.37 for customer-service tasks, and -0.64 for search tasks. No task type shows the positive relation the rule relies on. A search task that has finished 10 steps has 4.38 steps left on average, against 11.76 at the start, yet the rule moves it to the back.

A single early prediction is weak for a different reason: the model knows least at the start. On test examples the Kendall tau-b between the trees' predictions and true remaining work is 0.42 before a task's first step and 0.54 to 0.55 before steps 2 to 5, so one observed step already sharpens the ranking. Table 3 gives the predictor's accuracy on all 17,639 test examples. Over all of them the trees have a log-scale error of 0.79 and a tau-b of 0.56, against 1.27 and 0.14 for average by step. Adding the request text helps most before the first step (tau-b 0.51 against 0.42), when the trees have nothing else to read.

**Table 3.** Accuracy of the remaining-work predictors on test examples, by step of the task and by task type, without the prefix cache. Error is the root of the mean squared error of log(1 + seconds of remaining work); lower is better. Tau-b is between predicted and true remaining work; higher is better. Trees is the predictor of ours, and text adds the 64 request-text features.

| Examples | Number | Error: average by step | Error: trees | Error: trees plus text | Tau-b: trees | Tau-b: trees plus text |
|---|---|---|---|---|---|---|
| All | 17,639 | 1.27 | 0.79 | 0.75 | 0.56 | 0.59 |
| Step 1 | 2,769 | 1.14 | 0.79 | 0.73 | 0.42 | 0.51 |
| Step 2 | 2,670 | 1.32 | 0.76 | 0.74 | 0.55 | 0.59 |
| Step 3 | 2,215 | 1.25 | 0.76 | 0.73 | 0.54 | 0.58 |
| Step 4 | 1,901 | 1.27 | 0.78 | 0.75 | 0.55 | 0.58 |
| Step 5 | 1,584 | 1.23 | 0.77 | 0.75 | 0.54 | 0.57 |
| Steps 6 to 10 | 4,596 | 1.32 | 0.82 | 0.79 | 0.51 | 0.53 |
| Step 11 and later | 1,904 | 0.96 | 0.73 | 0.69 | 0.31 | 0.28 |
| Tool calling | 4,340 | 1.19 | 0.86 | 0.82 | 0.39 | 0.43 |
| Customer service | 6,113 | 1.40 | 0.72 | 0.69 | 0.30 | 0.37 |
| Search | 7,186 | 1.12 | 0.79 | 0.75 | 0.26 | 0.30 |

### 6.3 Ablations: what each part buys

The ablations of Section 4.4 show which parts matter. Predicting once is not enough: ours takes 13.3% ± 6.8 less time than predict once at 95% load, and the gain is present at every load (Table 2). Subtracting the work done does not keep one prediction current either. Counting down is in fact worse (341.4 against 327.9 s at 95% load, a paired difference of 4.1% ± 1.8), and in the real mix it orders the queue about as well as chance. As in Section 2, subtracting work done from a wrong estimate leaves it wrong.

Refreshing alone is not enough. Average by step also re-predicts at every step, but it takes 337.1 s at 95% load against 284.2 s for ours (15.7% less for ours, a plain ratio of means). Re-predicting helps when the features describe the particular task and not just its step number.

Adding the request text gives no clear gain under Poisson arrivals (282.0 against 284.2 s at 95% load, with no paired range) and is faster all at once, and a prediction then costs 0.77 ms.

## 7. When it works and when it fails

### 7.1 Where it works best: tool-calling tasks

The averages above hide large differences between task types. Figure 4 shows each type run alone at 95% load. On tool-calling tasks ours takes 17.9% ± 6.4 less time than predict once, 21.3% ± 5.8 less than predict once, count down, 5.4% ± 3.2 less than Agentix-style, and 2.5% ± 2.0 less than the SSJF stand-in with true lengths. The ranking score rises from 0.05 for predict once to 0.41 for ours. In these tasks the number of steps done says almost nothing about the number left, so neither a starting estimate nor a countdown can order the queue, while features such as the latest tool's name and the size of its result change with every step. Tool-calling tasks are 71% of the real mix, so they account for most of the real-mix gain over predict once and predict once, count down. The gain over Agentix-style is a different matter: it is smallest on tool-calling tasks (5.4%, against 12.4% for customer service and 20.2% for search).

Search tasks (right panel) behave differently. Ours takes 20.2% ± 7.2 less time than Agentix-style and 7.6% ± 2.7 less than predict once, but it ties predict once, count down (0.2% ± 0.5) and the SSJF stand-in with true lengths (1.7% ± 2.5 slower). A search task that has done more steps has fewer left (Section 6.2), so counting down already tracks its progress. With only 618 search test tasks, trials largely reuse the same ones.

![Figure 4](figures/fig5.png)

**Figure 4.** Each task type run alone at 95% load with no prefix cache (20 trials of 500 tasks). Dots are the percent less mean task time with ours than with the scheduler at the left, with 95% ranges of the paired difference. Left of zero means ours is slower, and a bar that crosses zero is a tie. The horizontal scales differ.

### 7.2 Failure 1: customer-service tasks

On customer-service tasks alone the SSJF stand-in with true lengths wins. At 95% load it takes 235.8 s and ours takes 259.2 s, so ours is 9.9% ± 5.8 slower. Ours still beats FCFS (by 11.4% ± 4.3) and Agentix-style (by 12.4% ± 5.4), but it only ties predict once, count down (0.5% ± 1.5). Agentix-style adds little here: its tuned cutoff is 256 s, the largest we tried, and at that value it acts much like FCFS (295.8 against 292.5 s). The 11 features separate these tasks poorly: the ranking score of ours within this type is 0.27, and ours is 29.9% above the oracle (a plain ratio of means). The stand-in is given each reply's true length, and with synthetic errors it ties ours (0.5% ± 4.3). We ran no experiment that isolates why exact step lengths beat estimates of remaining work on this type, so we do not claim a cause.

### 7.3 Failure 2: a task type the predictor never saw

The worst case is a kind of task that is absent from the training data. We retrained the trees with every search task removed and tested the scheduler on search tasks only, 200 per trial (Figure 5a). On the search test tasks the trees' Kendall tau-b falls from 0.26, when search was in training, to -0.11, which is worse than a random order. The scheduler then does harm. At 95% load ours is 8.9% ± 3.6 slower than FCFS (1,724.4 against 1,583.8 s) and 24.2% ± 9.3 slower than the SSJF stand-in with true lengths, and its p95 task time is 6,363.4 s, against 3,197.5 s for FCFS. A likely reason the failure is this severe is the refreshing itself: a model that ranks backwards is consulted before every step, so the wrong order is applied again each time. The two ablations consult the same trees once per task and do better: predict once takes 1,498.1 s and predict once, count down 1,406.5 s, which is 11.2% ± 3.6 less than FCFS. We did not isolate why counting down helps here when it hurts in the real mix. One candidate is the pattern noted in Section 7.1: on search tasks the service subtracted tracks progress, whatever the first prediction was.

New subject matter alone does not cause this. When we held out 98 customer-service topics instead, the trees ranked the unseen topics as well as trees trained on them (tau-b 0.316 against 0.320), and ours was still 7.7% ± 3.1 faster than FCFS. The failure comes from a new kind of task, for which ours has no fallback.

### 7.4 Settings that shrink the gain

Three settings leave ours ahead but by less. The first is slow tools (Figure 5b). As the median tool delay goes from 0.1 s to 60 s, the gain over the SSJF stand-in with true lengths at 95% load falls from 6.8% ± 3.1 to 1.5% ± 1.5, which is a tie, and the gain over Agentix-style falls from 7.1% ± 2.5 to 2.2% ± 1.0. With slow tools a task spends most of its time outside the server, so the order of the queue matters less: at a 60 s median even the oracle is only 2.2% below ours.

![Figure 5](figures/fig6.png)

**Figure 5.** Two settings in which the gain reverses or shrinks, at 95% load with no prefix cache. (a) Percent less mean task time with ours, using trees that never saw the held-out tasks, than with the scheduler at the left, with 95% ranges. Filled dots: all search tasks removed from training. Hollow dots: 98 customer-service topics removed. The last row compares against ours with trees trained on the full training split. (b) Gain of ours over three schedulers as the assumed median tool delay grows (real mix); shaded bands are 95% ranges of the paired difference, and the horizontal axis is not to scale.

The second setting is the prefix cache. With the cache on, the lead over the SSJF stand-in with true lengths at 95% load shrinks from 5.5% ± 2.7 to 2.5% ± 1.8, and at 80% load it is only 0.7% ± 0.7. SSJF ranks by how much a step writes and misses the cost of rereading the conversation. The cache removes most of that cost, so SSJF loses less by ignoring it. The lead over Agentix-style does not shrink (8.2% ± 3.0). Faster reading has a similar effect. In the uniform mix described next, with assumed speeds of 5,000 tokens per second for reading and 50 for writing and no cache, the lead over the SSJF stand-in at 95% load is 1.8% ± 1.2, against 10.2% ± 2.3 at the measured speeds.

The third setting is the task mix. When 500 tasks are drawn uniformly from the test split, about 22% are search tasks instead of 0.6%, and the gain over predict once at 95% load falls to 4.3% ± 2.1. Search tasks are long and easy to recognize at the start, so one prediction already separates them from the rest.

Taken together, re-predicting pays most when server load is high, tool waits are short relative to model time, tasks do not reveal their length at the start, and the task type was in the training data.

## 8. Limitations and conclusion

Everything in this report is simulated, and no agent model was served. The token speeds come from a small model on an old GPU without a serving engine, and our lead over SSJF depends on the ratio of reading to writing speed and on the cache (Section 7.4). A step's time is linear in its tokens whatever the number of busy slots, and steps are not batched. The conversations are synthetic and may be more regular than production traces, which would make remaining work easier to predict. Tool delays are assumed, user think time is zero, and steps are never preempted. Both baselines are stand-ins of our own (Section 5.2). We used the first 12,000 rows of each task type, not a random sample, and the trees were trained on that sample's mix of task types. Trials reuse one pool of 2,769 test tasks, so our ranges may be too narrow, we made many comparisons without correcting for their number, and each model was trained once.

**Changes from the proposal.** Four things differ from what we proposed. We did not build the fine-tuned BERT predictor; ours plus text, which adds 64 numbers derived from TF-IDF word statistics of the request, stands in for it. We trained the second target, remaining tool calls, but do not use it for scheduling: on test examples the trees reach a log-scale error of 0.56 and a tau-b of 0.56 on it, against 0.83 and 0.10 for average by step. We did not run the zero-shot test on SWE-smith, so held-out search is our only test on an unseen task type. And we used the first 12,000 rows of each type instead of the whole dataset, because a spot check found them similar to the rest.

Within those limits, the results support three statements. First, re-predicting remaining work after every step shortens mean task time: at 95% load by about 6% against Agentix-style and the SSJF stand-in with true lengths, and by 2.5% ± 1.8 against that stand-in when the prefix cache is on. Second, the gain comes from refreshing an estimate built on task-specific features: predicting once, counting down, and knowing only the step number each give much less. Third, the scheduler should not be trusted yet on a task type it was not trained on, where it is slower than first come first served. The next steps are a fallback for tasks that look unfamiliar, a trained SSJF predictor as a real baseline, and a run on a real serving engine.

## References

[1] L. Schrage. A Proof of the Optimality of the Shortest Remaining Processing Time Discipline. Operations Research, 16(3):687-690, 1968. doi:10.1287/opre.16.3.687

[2] H. Qiu, W. Mao, A. Patke, S. Cui, S. Jha, C. Wang, H. Franke, Z. T. Kalbarczyk, T. Başar, and R. K. Iyer. Efficient Interactive LLM Serving with Proxy Model-based Sequence Length Prediction. In 5th International Workshop on Cloud Intelligence / AIOps (AIOps '24), 2024. arXiv:2404.08509.

[3] M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica. Agentix: An Efficient Serving Engine for LLM Agents as General Programs. In 23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI '26), pages 2443-2459, 2026. Preprint titled "Autellix", arXiv:2502.13965, 2025.

[4] Z. Zheng, X. Ren, F. Xue, Y. Luo, X. Jiang, and Y. You. Response Length Perception and Sequence Scheduling: An LLM-Empowered LLM Inference Pipeline. In Advances in Neural Information Processing Systems 36 (NeurIPS), 2023. arXiv:2305.13144.

[5] Y. Fu, S. Zhu, R. Su, A. Qiao, I. Stoica, and H. Zhang. Efficient LLM Scheduling by Learning to Rank. In Advances in Neural Information Processing Systems 37 (NeurIPS), 2024. arXiv:2408.15792.

[6] R. Shahout, E. Malach, C. Liu, W. Jiang, M. Yu, and M. Mitzenmacher. Don't Stop Me Now: Embedding Based Scheduling for LLMs. In International Conference on Learning Representations (ICLR), 2025. arXiv:2410.01035.

[7] M. Mitzenmacher. Scheduling with Predictions and the Price of Misprediction. In 11th Innovations in Theoretical Computer Science Conference (ITCS 2020), LIPIcs volume 151, pages 14:1-14:18, 2020. doi:10.4230/LIPIcs.ITCS.2020.14

[8] C. Lin, Z. Han, C. Zhang, Y. Yang, F. Yang, C. Chen, and L. Qiu. Parrot: Efficient Serving of LLM-based Applications with Semantic Variable. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI '24), pages 929-945, 2024.

[9] B. Zhu, C. Chen, X. Fan, and Y. Zhu. LLMSched: Uncertainty-Aware Workload Scheduling for Compound LLM Applications. arXiv:2504.03444, 2025.

[10] NVIDIA Corporation. Nemotron-SFT-Agentic-v2 (dataset). Hugging Face, 2025. https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2 (accessed December 10, 2026).

[11] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In Advances in Neural Information Processing Systems 30 (NIPS), 2017.
