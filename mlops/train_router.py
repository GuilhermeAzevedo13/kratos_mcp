#!/usr/bin/env python3
"""Train a route classifier with Transformers or SetFit."""
import argparse
import json
import random
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='mlops/datasets/router.jsonl')
    p.add_argument('--label-field', default='label', help='Use e.g. issue_type for issues.jsonl')
    p.add_argument('--model', default='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    p.add_argument('--mode', choices=('setfit', 'transformers'), default='transformers')
    p.add_argument('--output-dir', default='mlops/checkpoints/router')
    p.add_argument('--optuna-trials', type=int, default=15)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--teacher-logits', help='JSONL teacher logits, one array per row')
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--temperature', type=float, default=2.0)
    return p


def load_rows(path, label_field):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or any('text' not in row or label_field not in row for row in rows):
        raise ValueError(f'dataset must contain text and {label_field!r} in each JSONL row')
    return rows


def main():
    args = parser().parse_args()
    import numpy as np
    import optuna
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    from datasets import Dataset
    random.seed(args.seed); np.random.seed(args.seed)
    rows = load_rows(args.dataset, args.label_field)
    labels = sorted({str(r[args.label_field]) for r in rows})
    label_to_id = {v: i for i, v in enumerate(labels)}
    train, valid = train_test_split(rows, test_size=0.2, random_state=args.seed, stratify=[str(r[args.label_field]) for r in rows])
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / 'label_map.json').write_text(json.dumps({'label_to_id': label_to_id, 'id_to_label': labels}, indent=2), encoding='utf-8')
    if args.mode == 'setfit':
        from setfit import SetFitModel, SetFitTrainer, TrainingArguments as SetFitArgs
        model = SetFitModel.from_pretrained(args.model, labels=labels)
        trainer = SetFitTrainer(model=model, train_dataset=Dataset.from_list([{'text':r['text'],'label':label_to_id[str(r[args.label_field])]} for r in train]),
            eval_dataset=Dataset.from_list([{'text':r['text'],'label':label_to_id[str(r[args.label_field])]} for r in valid]),
            args=SetFitArgs(num_epochs=args.epochs, batch_size=16, seed=args.seed))
        trainer.train(); trainer.model.save_pretrained(out)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def encode(part):
        data = Dataset.from_list([{'text':r['text'], 'labels':label_to_id[str(r[args.label_field])]} for r in part])
        return data.map(lambda b: tokenizer(b['text'], truncation=True), batched=True, remove_columns=['text'])
    train_ds, eval_ds = encode(train), encode(valid)
    teacher = None
    if args.teacher_logits:
        teacher = np.asarray([json.loads(line) for line in Path(args.teacher_logits).read_text().splitlines() if line.strip()], dtype='float32')
        if len(teacher) != len(rows): raise ValueError('teacher logits must have one row per dataset example')
        id_by_text = {r['text']: i for i, r in enumerate(rows)}
        train_ds = train_ds.add_column('teacher_logits', [teacher[id_by_text[r['text']]].tolist() for r in train])
        eval_ds = eval_ds.add_column('teacher_logits', [teacher[id_by_text[r['text']]].tolist() for r in valid])
    def objective(trial):
        lr = trial.suggest_float('learning_rate', 1e-6, 5e-5, log=True)
        alpha = trial.suggest_float('alpha', 0.1, 0.9) if teacher is not None else args.alpha
        temp = trial.suggest_float('temperature', 1.0, 5.0) if teacher is not None else args.temperature
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels), id2label={i:v for i,v in enumerate(labels)}, label2id=label_to_id)
        class DistillTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                tlogits = inputs.pop('teacher_logits', None); outputs=model(**inputs); loss=outputs.loss
                if tlogits is not None:
                    import torch
                    kd=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(outputs.logits/temp,dim=-1), torch.nn.functional.softmax(tlogits.to(outputs.logits.device)/temp,dim=-1), reduction='batchmean')*temp*temp
                    loss=(1-alpha)*loss+alpha*kd
                return (loss, outputs) if return_outputs else loss
        tr=DistillTrainer(model=model,args=TrainingArguments(output_dir=str(out/'trial'), num_train_epochs=args.epochs, learning_rate=lr, seed=args.seed, eval_strategy='epoch', save_strategy='no', report_to=[]),train_dataset=train_ds,eval_dataset=eval_ds,processing_class=tokenizer,compute_metrics=lambda e:{'accuracy':accuracy_score(e.label_ids,e.predictions.argmax(-1))})
        tr.train(); score=tr.evaluate()['eval_accuracy']
        trial.set_user_attr('alpha', alpha); trial.set_user_attr('temperature', temp)
        return score
    study=optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=args.seed), pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=args.optuna_trials)
    best=study.best_trial
    model=AutoModelForSequenceClassification.from_pretrained(args.model,num_labels=len(labels),id2label={i:v for i,v in enumerate(labels)},label2id=label_to_id)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(out/'final'),num_train_epochs=args.epochs,learning_rate=best.params['learning_rate'],seed=args.seed,save_strategy='no',report_to=[]),train_dataset=train_ds,processing_class=tokenizer)
    trainer.train(); trainer.save_model(out); tokenizer.save_pretrained(out)


if __name__ == '__main__':
    main()
