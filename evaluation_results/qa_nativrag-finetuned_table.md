## RAG QA results on 6180 test samples (KB:qa, model: nativrag-finetuned, top-k: 5, BERTScore: bert-base-multilingual-cased).

| Country | Language | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|---|
| Bangladesh | English | 1113 | 0.7688 | 0.7465 | 0.7565 | 0.1646 | 0.3729 |
| India | Hindi | 2745 | 0.7166 | 0.7196 | 0.7160 | 0.0848 | 0.2321 |
| Qatar | English | 2322 | 0.7657 | 0.7384 | 0.7507 | 0.1644 | 0.3596 |
| Overall | - | 6180 | 0.7445 | 0.7315 | 0.7363 | 0.1291 | 0.3054 |

### Overall, by retrieval of the reference answer

| Reference answer | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|
| In retrieved context | 1054 | 0.8409 | 0.8556 | 0.8463 | 0.4859 | 0.5902 |
| Not in retrieved context | 5126 | 0.7246 | 0.7060 | 0.7137 | 0.0557 | 0.2468 |
