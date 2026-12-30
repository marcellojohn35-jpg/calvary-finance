"""Optional offline/PC fine-tuning of IndoBERT-Lite for intent classification.

Requires PyTorch, transformers and model assets. No customer data, no uploading.
Selects checkpoint on validation macro F1; test is scored only after selection.
"""
import argparse, json, random
from pathlib import Path
from nlu_lab.dataset import generate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model", default="indobenchmark/indobert-lite-base-p2")
    p.add_argument("--output",default="nlu_lab/artifacts/indobert")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--safe-only",action="store_true",help="Require SafeTensors weights")
    p.add_argument("--replace-head",action="store_true",help="Reinitialize incompatible classifier head for a prior fine-tuned model")
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1: p.error("positive epochs and batch size required")
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, BertTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, f1_score
    random.seed(142); torch.manual_seed(142)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(142)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows=generate()
    labels=sorted({r["intent"] for r in rows})
    label2id={v:i for i,v in enumerate(labels)}
    id2label={i:v for v,i in label2id.items()}
    # IndoBERT-Lite P2 publishes WordPiece vocab.txt despite ALBERT model_type.
    wordpiece = args.model == "indobenchmark/indobert-lite-base-p2" or (Path(args.model)/"vocab.txt").is_file()
    tokenizer_cls = BertTokenizer if wordpiece else AutoTokenizer
    tokenizer=tokenizer_cls.from_pretrained(args.model,local_files_only=args.local_files_only)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,num_labels=len(labels),label2id=label2id,id2label=id2label,local_files_only=args.local_files_only,use_safetensors=True if args.safe_only else None,ignore_mismatched_sizes=args.replace_head).to(device)
    def batch(rows):
        features=tokenizer([r["text"] for r in rows],padding=True,truncation=True,max_length=96,return_tensors="pt")
        features["labels"]=torch.tensor([label2id[r["intent"]] for r in rows],dtype=torch.long)
        return {k:v.to(device) for k,v in features.items()}
    def loader(split,shuffle=False):
        return DataLoader([r for r in rows if r["split"]==split],batch_size=args.batch_size,collate_fn=batch,shuffle=shuffle,num_workers=0)
    train=loader("train",True); validation=loader("validation"); test=loader("test")
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0.01)
    def evaluate(net,data):
        net.eval(); preds=[]; actual=[]
        with torch.inference_mode():
            for b in data:
                actual.extend(b["labels"].cpu().tolist())
                preds.extend(net(**b).logits.argmax(dim=-1).cpu().tolist())
        return {"accuracy":float(accuracy_score(actual,preds)),"macro_f1":float(f1_score(actual,preds,labels=list(range(len(labels))),average="macro",zero_division=0))}
    out=Path(args.output)
    if out.exists() and any(out.iterdir()): raise SystemExit("Output exists; choose a new directory to preserve previous models.")
    out.mkdir(parents=True,exist_ok=True)
    best=-1; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0
        for b in train:
            optimizer.zero_grad(set_to_none=True)
            loss=model(**b).loss; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); total+=loss.item()
        val=evaluate(model,validation)
        history.append(dict(epoch=epoch,loss=total/len(train),**val)); print(history[-1],flush=True)
        if val["macro_f1"]>best:
            best=val["macro_f1"]; model.save_pretrained(out); tokenizer.save_pretrained(out)
    del optimizer,model
    model=AutoModelForSequenceClassification.from_pretrained(out,local_files_only=True).to(device)
    result={"base_model":args.model,"device":str(device),"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"history":history,"test":evaluate(model,test),"note":"Synthetic holdout only; intent classification only."}
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
