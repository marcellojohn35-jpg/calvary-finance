"""Evaluate raw V0.1 and trained candidate on exact same held-out template groups."""
import json, time
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
from nlu import classifier, parse
from nlu_lab.dataset import generate

ROOT=Path(__file__).parent

def metrics(y, pred):
    return dict(accuracy=round(accuracy_score(y,pred),4),macro_f1=round(f1_score(y,pred,average="macro",zero_division=0),4),
                per_intent=classification_report(y,pred,output_dict=True,zero_division=0))

def main():
    rows=generate()
    d={split:[r for r in rows if r["split"]==split] for split in ("train","validation","test")}
    assert all(not ({r["group"] for r in d[a]} & {r["group"] for r in d[b]}) for a,b in [("train","test"),("validation","test"),("train","validation")])
    train=d["train"]; test=d["test"]; x=[r["text"] for r in test]; y=[r["intent"] for r in test]
    model=make_pipeline(FeatureUnion([("chars",TfidfVectorizer(analyzer="char",ngram_range=(2,5),sublinear_tf=True)),("words",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True))]),LogisticRegression(C=8,max_iter=500))
    t=time.perf_counter(); model.fit([r["text"] for r in train],[r["intent"] for r in train]); training=time.perf_counter()-t
    old=classifier().predict(x).tolist()
    hybrid=[parse(s)["intent"] for s in x]
    start=time.perf_counter(); candidate=model.predict(x).tolist(); latency=(time.perf_counter()-start)/len(x)*1000
    val=d["validation"]; val_pred=model.predict([r["text"] for r in val])
    report={"note":"Synthetic template holdout; not a real-user benchmark; candidate tests intent only, not accounting or slot accuracy.",
            "counts":{k:len(v) for k,v in d.items()},"test_label_counts":dict(Counter(y)),
            "baseline_raw":metrics(y,old),"baseline_hybrid":metrics(y,hybrid),"candidate":metrics(y,candidate),
            "candidate_validation":metrics([r["intent"] for r in val],val_pred),
            "candidate_training_seconds":round(training,3),"batch_ms_per_message":round(latency,4),
            "candidate_errors":[{"text":s,"expected":a,"predicted":b} for s,a,b in zip(x,y,candidate) if a!=b]}
    artifact=ROOT/"artifacts";artifact.mkdir(exist_ok=True)
    joblib.dump(model,artifact/"intent.joblib",compress=3)
    report["candidate_artifact_bytes"]=(artifact/"intent.joblib").stat().st_size
    (ROOT/"benchmark.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:report[k] for k in ["counts","candidate_training_seconds","batch_ms_per_message","candidate_artifact_bytes"]},indent=2))
    for k in ("baseline_raw","baseline_hybrid","candidate","candidate_validation"):
        print(k,report[k]["accuracy"],report[k]["macro_f1"])
if __name__=="__main__": main()
