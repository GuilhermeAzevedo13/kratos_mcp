#!/usr/bin/env python3
"""Contrastively fine-tune a multilingual sentence retriever."""
import argparse
import json
import random
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='mlops/datasets/retriever_pairs.jsonl'); p.add_argument('--model',default='intfloat/multilingual-e5-small')
    p.add_argument('--output-dir',default='mlops/checkpoints/retriever'); p.add_argument('--optuna-trials',type=int,default=10)
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--max-length',type=int,default=256); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    import numpy as np
    import optuna
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from sklearn.model_selection import train_test_split
    random.seed(a.seed); np.random.seed(a.seed)
    rows=[json.loads(x) for x in Path(a.dataset).read_text(encoding='utf-8').splitlines() if x.strip()]
    if len(rows)<2 or any(not all(k in r for k in ('query','positive')) for r in rows): raise ValueError('rows require query and positive fields')
    unique_queries=sorted({r['query'] for r in rows})
    if len(unique_queries)>=2:
        train_queries,valid_queries=train_test_split(unique_queries,test_size=.2,random_state=a.seed)
        train_set=set(train_queries)
        train=[r for r in rows if r['query'] in train_set]
        valid=[r for r in rows if r['query'] not in train_set]
    else:
        train,valid=train_test_split(rows,test_size=.2,random_state=a.seed)
    def examples(items): return [InputExample(texts=[str(r['query']),str(r['positive'])]) for r in items]
    def score(model):
        queries=model.encode(['query: '+str(r['query']) for r in valid],normalize_embeddings=True); docs=model.encode(['passage: '+str(r['positive']) for r in valid],normalize_embeddings=True)
        sims=queries@docs.T; ranks=np.argsort(-sims,axis=1); rr=[1/(int(np.where(row==i)[0][0])+1) if i in row[:5] else 0 for i,row in enumerate(ranks)]
        pos=np.diag(sims); neg=sims[~np.eye(len(valid),dtype=bool)]
        return float(np.mean(rr)) if len(valid)>1 else float(np.mean(pos)-np.mean(neg))
    def objective(t):
        lr=t.suggest_float('learning_rate',1e-6,5e-5,log=True); warm=t.suggest_float('warmup_ratio',0,.2); bs=t.suggest_categorical('batch_size',[8,16,32])
        model=SentenceTransformer(a.model); model.max_seq_length=a.max_length
        loader=__import__('torch').utils.data.DataLoader(examples(train),shuffle=True,batch_size=bs)
        model.fit(train_objectives=[(loader,losses.MultipleNegativesRankingLoss(model))],epochs=a.epochs,warmup_steps=int(len(loader)*a.epochs*warm),optimizer_params={'lr':lr},show_progress_bar=False)
        value=score(model); t.set_user_attr('cosine_separation',value); return value
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=a.seed),pruner=optuna.pruners.MedianPruner()); study.optimize(objective,n_trials=a.optuna_trials)
    best=study.best_params; model=SentenceTransformer(a.model); model.max_seq_length=a.max_length
    loader=__import__('torch').utils.data.DataLoader(examples(rows),shuffle=True,batch_size=best['batch_size'])
    model.fit(train_objectives=[(loader,losses.MultipleNegativesRankingLoss(model))],epochs=a.epochs,warmup_steps=int(len(loader)*a.epochs*best['warmup_ratio']),optimizer_params={'lr':best['learning_rate']},show_progress_bar=False)
    model.save(a.output_dir)

if __name__=='__main__': main()
