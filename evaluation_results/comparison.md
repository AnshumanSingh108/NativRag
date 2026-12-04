## Runs side by side

| Run | N | BERT-F1 | BLEU | ROUGE-1 | BERT-F1 Bangladesh | BERT-F1 India | BERT-F1 Qatar | Capped | Same language |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | 6180 | 0.7363 | 0.1291 | 0.3054 | 0.7565 | 0.7160 | 0.7507 | 90 | 99.7% |
| Base + RAG | 6180 | 0.6482 | 0.0268 | 0.1377 | 0.6458 | 0.6460 | 0.6520 | 1353 | 84.4% |
| Fine-tuned, no RAG | 6180 | 0.7045 | 0.0392 | 0.2287 | 0.7173 | 0.6910 | 0.7142 | 184 | 99.9% |
| Base, no RAG | 6180 | 0.6318 | 0.0107 | 0.1157 | 0.6536 | 0.6052 | 0.6529 | 2757 | 100.0% |

## Paired differences

| Contrast (A - B) | A | B | N | Δ BERT-F1 | Δ BLEU | Δ ROUGE-1 | Δ BERT-F1 Bangladesh | Δ BERT-F1 India | Δ BERT-F1 Qatar |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuning effect, with RAG | Fine-tuned + RAG | Base + RAG | 6180 | +0.0881 [+0.0857, +0.0905]* | +0.1023 [+0.0959, +0.1087]* | +0.1677 [+0.1617, +0.1737]* | +0.1107 [+0.1053, +0.1159]* | +0.0700 [+0.0662, +0.0739]* | +0.0987 [+0.0946, +0.1026]* |
| Fine-tuning effect, no RAG | Fine-tuned, no RAG | Base, no RAG | 6180 | +0.0727 [+0.0709, +0.0744]* | +0.0285 [+0.0266, +0.0304]* | +0.1130 [+0.1096, +0.1164]* | +0.0637 [+0.0609, +0.0665]* | +0.0858 [+0.0826, +0.0891]* | +0.0614 [+0.0592, +0.0637]* |
| RAG effect, fine-tuned model | Fine-tuned + RAG | Fine-tuned, no RAG | 6180 | +0.0319 [+0.0293, +0.0344]* | +0.0899 [+0.0832, +0.0969]* | +0.0766 [+0.0706, +0.0826]* | +0.0392 [+0.0331, +0.0455]* | +0.0250 [+0.0214, +0.0285]* | +0.0364 [+0.0323, +0.0406]* |
| RAG effect, base model | Base + RAG | Base, no RAG | 6180 | +0.0164 [+0.0148, +0.0180]* | +0.0160 [+0.0146, +0.0175]* | +0.0219 [+0.0192, +0.0250]* | -0.0078 [-0.0116, -0.0043]* | +0.0408 [+0.0384, +0.0431]* | -0.0009 [-0.0034, +0.0014] |

Differences are A - B over the same questions; brackets are paired bootstrap 95% CIs (2000 resamples); * = interval excludes 0. 'Capped' = answers cut at the 512-token cap. 'Same language' = share of answers written in the same script (Latin / Devanagari / Bengali) as the question.
