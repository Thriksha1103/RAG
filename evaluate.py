import json
from rag import answer

with open("test_set.json", encoding="utf-8") as f:
    tests = json.load(f)
LLM_MODEL = "llama3.2:1b"
retrieval_ok, answer_ok = 0, 0
for t in tests:
    ans, hits = answer(t["question"])
    r = t["source"] in [h["source"] for h in hits]
    a = all(k.lower() in ans.lower() for k in t["keywords"])
    retrieval_ok += r
    answer_ok += a
    print(f"Q: {t['question']}\n  Retrieval: {'✔' if r else '✘'} | Answer: {'✔' if a else '✘'}")
    print(f"  Model: {ans[:150]}\n")

n = len(tests)
print(f"Retrieval accuracy: {retrieval_ok}/{n} = {retrieval_ok/n:.0%}")
print(f"Answer accuracy:    {answer_ok}/{n} = {answer_ok/n:.0%}")