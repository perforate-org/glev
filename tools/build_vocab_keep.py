"""Count token frequencies over training + eval prompts and write the kept-vocabulary list."""
import json
from collections import Counter
from pathlib import Path
import laya

ROOT=Path(__file__).resolve().parent.parent.parent
GOLDEN=ROOT/'demo/knowledge/eval/routing'
DESCS=json.loads((ROOT/'target/laya-routing/descriptions.json').read_text())
ORDER=["citation-reach","document-text-search","shortest-path","team-readable-documents","variable-length-reach","none-of-these"]
NONE="none-of-these"
KEEP=int(__import__('os').environ.get('VOCAB_KEEP','32000'))
agent=laya.load("target/laya-routing/model20-distil14b",device="cpu")
CRITERIA={k:(DESCS['none'] if k==NONE else DESCS[k]) for k in ORDER}
internal={'route':agent._to_internal({'type':'choice','instructions':'Which prepared query answers this question?','criteria':CRITERIA})}
counter=Counter()
for line in open(ROOT/'target/laya-routing/train-large-rows.jsonl'):
    line=line.strip()
    if line: counter.update(agent._encode_state(json.loads(line)['state'],['route'],internal)[0]['ids'])
for name in ('dev','wild-handwritten-2026-11-09','blind-2026-11-09'):
    for line in open(GOLDEN/f'{name}.jsonl'):
        line=line.strip()
        if line: counter.update(agent._encode_state(json.loads(line)['question'],['route'],internal)[0]['ids'])
# Special tokens always kept.
keep=sorted(set(counter) | {0,1,2,4})
for token, _ in counter.most_common(KEEP):
    if token not in keep: keep.append(token)
keep=sorted(keep)[:KEEP] if len(keep)>KEEP else sorted(keep)
covered=sum(v for k,v in counter.items() if k in set(keep))
print('unique',len(counter),'keep',len(keep),'coverage',round(100*covered/sum(counter.values()),3),'%')
out=ROOT/'target/canister-infer/vocab-keep.json'
out.write_text(json.dumps({'keep':keep,'vocab_size':len(keep),'unk_index':0}))
print('wrote',out)
