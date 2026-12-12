"""Youssef Malak Halim | ID 24030028
DFA transition-perturbation experiment. Requires numpy, pandas, matplotlib.
Run: python Youssef_Malak_DFA_Experiment.py
"""
import random
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED=24030028
N=1500
ALPHABET=("a","b")
rng=random.Random(SEED)

def shortest_reset_word(trans,n):
    start=frozenset(range(n)); queue=deque([(start,"")]); seen={start}
    while queue:
        subset,word=queue.popleft()
        if len(subset)==1: return word
        for ai,symbol in enumerate(ALPHABET):
            nxt=frozenset(trans[s][ai] for s in subset)
            if nxt not in seen:
                seen.add(nxt); queue.append((nxt,word+symbol))
    return None

def features(trans,n):
    indeg=[0]*n; ranks=[]; loops=0
    for ai in range(len(ALPHABET)):
        image=set()
        for s in range(n):
            t=trans[s][ai]; image.add(t); indeg[t]+=1; loops+=int(s==t)
        ranks.append(len(image))
    return {"states":n,"alphabet_size":len(ALPHABET),"self_loops":loops,
            "min_letter_rank":min(ranks),"max_letter_rank":max(ranks),
            "mean_letter_rank":float(np.mean(ranks)),
            "indegree_variance":float(np.var(indeg)),
            "max_indegree":max(indeg),
            "zero_indegree_states":sum(x==0 for x in indeg)}

rows=[]
for i in range(N):
    n=rng.randint(4,7)
    original=[[rng.randrange(n) for _ in ALPHABET] for _ in range(n)]
    w0=shortest_reset_word(original,n)
    changed=[r[:] for r in original]
    state=rng.randrange(n); ai=rng.randrange(len(ALPHABET))
    old=changed[state][ai]
    new=rng.choice([x for x in range(n) if x!=old])
    changed[state][ai]=new
    w1=shortest_reset_word(changed,n)
    row=features(original,n)
    row.update({"sample_id":i+1,"original_synchronizing":w0 is not None,
      "perturbed_synchronizing":w1 is not None,
      "original_reset_threshold":len(w0) if w0 is not None else np.nan,
      "perturbed_reset_threshold":len(w1) if w1 is not None else np.nan,
      "mutation_state":state,"mutation_symbol":ALPHABET[ai],
      "old_target":old,"new_target":new,
      "threshold_change":len(w1)-len(w0) if w0 is not None and w1 is not None else np.nan,
      "original_reset_word":w0 or "","perturbed_reset_word":w1 or ""})
    rows.append(row)

df=pd.DataFrame(rows)
df.to_csv("Youssef_Malak_DFA_Perturbation_Dataset.csv",index=False)
lost=int((df.original_synchronizing & ~df.perturbed_synchronizing).sum())
gained=int((~df.original_synchronizing & df.perturbed_synchronizing).sum())
stable_sync=int((df.original_synchronizing & df.perturbed_synchronizing).sum())
stable_non=int((~df.original_synchronizing & ~df.perturbed_synchronizing).sum())
both=df[df.original_synchronizing & df.perturbed_synchronizing]
delta=both.threshold_change.dropna()
print("Generated:",len(df))
print("Sync -> Sync:",stable_sync)
print("Sync -> Non-sync:",lost)
print("Non-sync -> Sync:",gained)
print("Non-sync -> Non-sync:",stable_non)
if len(delta):
 print("Mean absolute threshold change:",round(delta.abs().mean(),4))
 print("Median absolute threshold change:",round(delta.abs().median(),4))
 print("Unchanged threshold (%):",round((delta==0).mean()*100,2))
plt.figure(figsize=(7,4))
plt.bar(["Sync->Sync","Sync->Non-sync","Non-sync->Sync","Non-sync->Non-sync"],
        [stable_sync,lost,gained,stable_non])
plt.ylabel("Count"); plt.title("Effect of one transition perturbation")
plt.tight_layout(); plt.savefig("Youssef_DFA_Synchronization_Impact.png",dpi=180); plt.close()
plt.figure(figsize=(7,4))
if len(delta): plt.hist(delta,bins="auto",edgecolor="black")
plt.xlabel("Reset-threshold change"); plt.ylabel("Count")
plt.title("Threshold change when both versions synchronize")
plt.tight_layout(); plt.savefig("Youssef_DFA_Threshold_Change.png",dpi=180); plt.close()
