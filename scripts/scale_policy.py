"""Budget-matched policies. Only observe() may reveal measurements."""
from __future__ import annotations

import json
import math
import random
import time

from scripts import agent_qwen as lm, agent_search, retrieval_policies as frozen
from scripts import scale_controls
from tdmodel.horizon_metrics import check

FULL = 6400 * 512
GROUPS = (0, 4, 8)
BASE = (.075, 8, 'adamw')
JOBS = (BASE, (.0001, 16, 'adam'), (.20, 16, 'adamw'))
SCREEN = ('qwen', 'blend50', 'early', 'rp_local', 'reversal_split',
          'blend25', 'blend75', 'reuse_low', 'blend_qwen', 'qwen_both', 'blend_both')
METHODS = ('reuse_32', 'two_low', 'grid', 'balanced_grid', 'qwen_direct',
           *SCREEN, *scale_controls.CONTROLS)
BALANCED = (0, 2, 5, 7, 8, 11)


def configs(joint, rotation):
    """Rotate the three bundles across panels, independently of seed and size."""
    result = []
    for i, idx in enumerate(agent_search.NO_AGENT):
        wd, batch, optimizer = JOBS[(i//4 + rotation) % 3] if joint else BASE
        result.append(dict(lr=lm.RATES[idx], wd=wd, batch=batch, optimizer=optimizer))
    return result


def context(row):
    return (f"Minimize final validation loss (nats per byte) on {row['dataset']} "
            f"English prose. Two-block causal mixer, {row['parameters']} parameters. "
            f"Train on {row['train_bytes']} bytes, {FULL} sampled byte targets total per fit. "
            "Context 64, betas (0.9,0.95), clip 1, dropout 0.1, cosine decay after 5% warmup. "
            "B is sequences per update. Adam uses coupled weight decay, AdamW decoupled. "
            "Repeated data can reverse early rankings. Budget is six full fits. ")


def label(c):
    return f"{c['optimizer']} lr={c['lr']} wd={c['wd']} B={c['batch']}"


def query(prompt, menu):
    return dict(kind='rank', menu=list(menu), count=1, schema=lm.SCHEMA,
                prompt=prompt+"\nReply with only the single best letter.")


def checked_draw(draw, q):
    check(draw['query'] == q and draw['input_tokens'] > 0 and draw['output_tokens'] == 1
          and len(draw['steps']) == 1 and math.isfinite(draw['elapsed_s']) and draw['elapsed_s'] > 0,
          "Bad inference receipt")
    s = draw['steps'][0]
    probs, pos = s['probabilities'], s['position']
    check(len(probs) == len(q['menu']) and min(probs) >= 0 and abs(sum(probs)-1) < 1e-5
          and 0 <= s['allowed_mass'] <= 1.0001 and pos == probs.index(max(probs))
          and draw['answer'] == lm.LETTERS[pos] and draw['choices'] == [q['menu'][pos]],
          "Unverified Qwen choice")


def rank(row, cfg, traces, call):
    """Balance letter position. At the second gate only the two paid curves enter."""
    n = len(traces)
    orders = lm.ORDERS if n == 4 else ((0, 1), (1, 0))
    pct = (len(traces[0]['train']) - 1) * 5
    intro = context(row) + (
        f"\nCompare candidates at {pct}% of training. Points run from 0% in 5% increments. "
        "Which candidate will have the lowest validation loss after full training?")
    scores = [0.] * n
    for order in orders:
        lines = [intro]
        for letter, i in zip(lm.LETTERS, order):
            lines.append(f"{letter} {label(cfg[i])} " + " ".join(
                f"{key}={json.dumps(traces[i][key],separators=(',',':'))}" for key in ('train','validation')))
        draw = call(query('\n'.join(lines), order))
        for i, p in zip(order, draw['steps'][0]['probabilities'], strict=True):
            scores[i] += p / len(orders)
    return sorted(range(n), key=lambda i: (-scores[i], i))


def prefix(row, cfg, trace):
    # Original predictor assumes 512 tokens/update. Represent the schedule in
    # 512-target units so its exposure features describe the actual data reuse.
    return dict(steps=FULL//512, lr=cfg['lr'], parameters=row['parameters'],
                train_bytes=row['train_bytes'], schedule='cosine', **trace)


def action(name, row, cfg, peek, selector, call):
    full = {}
    def observe(i, pct):
        v = peek(i, pct)['validation'][-1]
        if pct == 100:
            full[i] = v
        return v

    def best():
        return min(full, key=lambda i: (full[i], i))

    seed = row['seed'] + row['train_bytes']
    if name in scale_controls.CONTROLS:
        chosen = scale_controls.choose(name, cfg, observe, seed)
        check(chosen == best(), "Non-minimal final validation loss")
    elif name == 'qwen_direct':
        history = []
        for rnd in range(6):
            menu = [i for i in range(12) if i not in full]
            random.Random(seed + rnd).shuffle(menu)
            prompt = context(row) + (
                f"\n{6-rnd} full fits left including this one. Pick the next configuration "
                "to try. Balance exploration and exploitation. Completed fits and final validation losses:\n")
            prompt += '\n'.join(history) + '\nUntried choices:\n'
            prompt += '\n'.join(f"{letter} {label(cfg[i])}" for letter, i in zip(lm.LETTERS, menu))
            i = call(query(prompt, menu))['choices'][0]
            history.append(f"{label(cfg[i])}: {observe(i,100):.5f}")
    elif name in SCREEN:
        for j in GROUPS:
            group = cfg[j:j+4]
            traces = [peek(i, 20) for i in range(j, j+4)]
            inputs = [prefix(row, c, t) for c, t in zip(group, traces, strict=True)]
            if name in ('qwen', 'qwen_both'):
                order = rank(row, group, traces, call)
            elif name == 'early':
                order = sorted(range(4), key=lambda i: (traces[i]['validation'][-1], i))
            elif name in ('rp_local', 'reversal_split'):
                order = selector(inputs)[name]
            else:
                order = frozen.order(name if name in frozen.HYBRIDS else 'blend50', selector, inputs)
                if name == 'blend_qwen':
                    votes = rank(row, group, traces, call)
                    order = sorted(range(4), key=lambda i: (3*order.index(i)+votes.index(i), votes.index(i), i))
            pair = sorted(j+i for i in order[:2])
            cont = [peek(i, 60) for i in pair]
            if name in ('qwen_both', 'blend_both'):
                winner = rank(row, [cfg[i] for i in pair], cont, call)[0]
            else:
                winner = min(range(2), key=lambda i: (cont[i]['validation'][-1], i))
            observe(pair[winner], 100)
    else:
        check(name in METHODS, "Unknown policy")
        offset = int(name == 'reuse_32' and FULL < 32*row['train_bytes'])
        ids = {'grid': range(6), 'balanced_grid': BALANCED}.get(name,
            [j+offset+k for j in GROUPS for k in (0, 1)])
        for i in ids:
            observe(i, 100)
    return best()


def decide(name, row, cfg, bank, selector, infer, replay=None):
    """Simulate each strategy on a common sealed bank and bill repeated calls fully."""
    check(len(cfg) == len(bank) == 12, "Expected twelve fits")
    seen, log, calls = [0]*12, [], []
    time_in_calls = 0.

    def peek(i, pct):
        check(type(i) is int and 0 <= i < 12 and type(pct) is int and
              seen[i] < pct <= 100 and pct % 5 == 0, 'Non-increasing or invalid observation')
        seen[i] = pct
        check(sum(seen) <= 600, "Budget exceeded")
        rec = bank[i]
        visible = {k: [round(v, 5) for v in rec[k][:pct//5+1]] for k in ('train', 'validation')}
        if pct == 100:
            visible['validation'][-1] = rec['validation'][-1]
        log.append([i, pct, lm.digest(visible)])
        return visible

    def call(q):
        nonlocal time_in_calls
        start = time.perf_counter()
        result = infer(q)
        time_in_calls += time.perf_counter() - start
        checked_draw(result, q)
        calls.append(result)
        return result

    start = time.perf_counter()
    choice = action(name, row, cfg, peek, selector, call)
    cpu = time.perf_counter() - start - time_in_calls
    check(sum(seen) == 600 and seen[choice] == 100, "Incomplete budget or choice")
    training_s = sum(rec['seconds'][pct//5] for rec, pct in zip(bank, seen, strict=True) if pct)
    model_s = sum(draw['elapsed_s'] for draw in calls)
    if replay is not None:
        cpu = replay['numeric_s']
    check(math.isfinite(cpu) and cpu >= 0 and training_s > 0, "Bad cost")
    result = dict(name=name, choice=choice, validation=bank[choice]['validation'][-1],
                  seen=seen, observations=log, targets=6*FULL,
                  updates=sum(p*FULL//(100*64*c['batch']) for p, c in zip(seen, cfg, strict=True)),
                  numeric_s=cpu, training_s=training_s, model_s=model_s,
                  seconds=training_s+cpu+model_s,
                  calls=[lm.digest(d['query']) for d in calls],
                  input_tokens=sum(d['input_tokens'] for d in calls),
                  output_tokens=sum(d['output_tokens'] for d in calls))
    if replay is not None:
        check(result == replay, f'Policy replay mismatch for {name}')
    return result
