"""Score matched pairs with the official scalar Skywork RM or the order-balanced Qwen judge."""
import argparse
import gzip
import json
import time
from pathlib import Path

from score_confirm import alpaca_rows, multipref_rows, helpsteer_examples
from disclosure_examples import disclosure_rows
from score_judge import qwen_inputs, score


def reward_scores(rows, model, tokenizer, qwen_tokenizer):
    import torch
    jobs=[]; result={}
    for row in rows:
        if max(len(q["input_ids"]) for q in qwen_inputs(qwen_tokenizer,row))>1536:
            continue
        pair=[]
        for key in ("response_1","response_2"):
            messages=[{"role":"user","content":row["prompt"]},{"role":"assistant","content":row[key]}]
            formatted=tokenizer.apply_chat_template(messages,tokenize=False)
            if tokenizer.bos_token and formatted.startswith(tokenizer.bos_token):
                formatted=formatted[len(tokenizer.bos_token):]
            pair.append(tokenizer(formatted,add_special_tokens=True,truncation=False))
        if max(len(s["input_ids"]) for s in pair)>1536:continue
        result[row["id"]]=[None,None]
        jobs.extend((row["id"],side,v) for side,v in enumerate(pair))
    jobs.sort(key=lambda r:len(r[2]["input_ids"]))
    with torch.inference_mode():
        for i in range(0,len(jobs),12):
            part=jobs[i:i+12]
            bat=tokenizer.pad([x[2] for x in part],padding=True,return_tensors="pt").to("cuda")
            logits=model(**bat,use_cache=False).logits[:,0].float().cpu().tolist()
            for (item,side,_),v in zip(part,logits):result[item][side]=v
    return {k:b-a for k,(a,b) in result.items()}


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("qwen","reward","alpaca","multipref","helpsteer","coval","infinity","outdir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--judge",choices=["sky","qwen"],required=True)
    a=p.parse_args()
    cv,inf=disclosure_rows(a.coval,a.infinity)
    datasets={"coval":cv,"infinity":inf}
    if a.judge=="sky":
        datasets.update(alpaca=alpaca_rows(a.alpaca),multipref=multipref_rows(a.multipref),
                        helpsteer=list(helpsteer_examples(a.helpsteer)))
        qt=AutoTokenizer.from_pretrained(a.qwen,local_files_only=True)
        tok=AutoTokenizer.from_pretrained(a.reward,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(
            a.reward,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa"
        ).eval().to("cuda")
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model.config.pad_token_id=tok.pad_token_id
        tok.padding_side="right"
    for name,rows in datasets.items():
        out=a.outdir/(name+("-sky.jsonl.gz" if a.judge=="sky" else "-7B.jsonl.gz"))
        if out.exists():raise FileExistsError(out)
        start=time.monotonic()
        if a.judge=="sky":
            margins=reward_scores(rows,model,tok,qt)
            label="Skywork/Skywork-Reward-V2-Llama-3.2-1B"
        else:
            margins=score(rows,a.qwen,"qwen")
            label="Qwen/Qwen2.5-7B-Instruct"
        with gzip.open(out,"xt") as f:
            for row in rows:
                if row["id"] not in margins:continue
                minimal={k:row[k] for k in ("group","id","retained","raw") if k in row}
                minimal.update(margin=margins[row["id"]],model=label,dataset=name)
                f.write(json.dumps(minimal)+"\n")
        print(json.dumps(dict(source=name,model=label,eligible=len(rows),scored=len(margins),seconds=time.monotonic()-start,
                              peak_GiB=torch.cuda.max_memory_allocated()/2**30)),flush=True)


if __name__=="__main__":main()
