## RAG QA results on 6180 test samples (KB: qa, model: llama3.2, top-k: 5, BERTScore: bert-base-multilingual-cased).

| Country | Language | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|---|
| Bangladesh | English | 1113 | 0.6094 | 0.6889 | 0.6458 | 0.0291 | 0.1235 |
| India | Hindi | 2745 | 0.6049 | 0.6984 | 0.6460 | 0.0243 | 0.1392 |
| Qatar | English | 2322 | 0.6143 | 0.6968 | 0.6520 | 0.0285 | 0.1427 |
| Overall | - | 6180 | 0.6093 | 0.6961 | 0.6482 | 0.0268 | 0.1377 |

### Overall, by retrieval of the reference answer

| Reference answer | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|
| In retrieved context | 1054 | 0.6237 | 0.7521 | 0.6797 | 0.0718 | 0.1983 |
| Not in retrieved context | 5126 | 0.6063 | 0.6846 | 0.6417 | 0.0175 | 0.1252 |
