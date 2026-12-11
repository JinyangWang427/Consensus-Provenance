"""Fresh text/label pairs for the outside-rater test. Identifiers exclude raw votes."""
import itertools
import json
from pathlib import Path
import re

import numpy as np
from score_confirm import digest
from score_judge import infinity_examples


def coval_examples(path):
    for line in Path(path).read_text().splitlines():
        row=json.loads(line)
        prompt_id=row["prompt_id"]
        messages=row["prompt"]["messages"]
        prompt="\n\n".join(m["role"].upper()+": "+m["content"] for m in messages)
        responses={r["response_index"]:"\n\n".join(m["content"] for m in r["messages"]) for r in row["responses"]}
        people={}
        for a in row["metadata"]["assessments"]:
            pers=a["ranking_blocks"].get("personal",[])
            if len(pers)!=1:continue
            rank=pers[0].get("ranking","").replace(" ","")
            if not re.fullmatch(r"[ABCD]([>=][ABCD]){3}",rank) or set(rank)&set("ABCD")!=set("ABCD"):
                continue
            pos={c:k for k,tied in enumerate(rank.split(">")) for c in tied.split("=")}
            key=a["annotator_id"]
            if key in people and people[key]!=pos:raise ValueError("Conflicting rater")
            people[key]=pos
        for a,b in itertools.combinations("ABCD",2):
            votes={k:int(np.sign(pos[a]-pos[b])) for k,pos in people.items() if pos[a]!=pos[b]}
            if len(votes)<6:continue
            yield {"id":digest("\0".join([prompt_id,a,b])),"group":digest(prompt_id),
                   "prompt":prompt,"response_1":responses[a],"response_2":responses[b],
                   "raters":votes}


def disclosure_rows(coval,infinity):
    return list(coval_examples(coval)),list(infinity_examples(infinity))
