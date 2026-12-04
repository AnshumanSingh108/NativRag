# Comparison of the four approaches

Fine-tuned vs base `llama3.2`, with vs without retrieval, on the same 6,180 test questions (Bangladesh, India, Qatar). Everything below is computed from the run files in this folder.

## Contents

1. Runs compared
2. Overall scores, all metrics
3. Scores by country, all metrics
4. Score distribution, overall
5. Retrieval split: was the reference answer in the retrieved documents?
6. Output behaviour: length, token cap and language
7. Language mismatches: question script -> answer script
8. Paired differences between runs, overall, all metrics
9. Paired differences by country, all metrics
10. Per-question winner among the four runs (highest BERT-F1)

## Table 1. Runs compared

What each run used. Every run: temperature 0.3, at most 512 new tokens, the same 6,180 test questions, the same scoring. † = the run file predates the prompt fingerprint; shown is the fingerprint of the current standard prompt, which is byte-identical to the one this run used (verified against the commit it ran at).

| Run | Model | Retrieval | Prompt | Knowledge base | top-k | Questions | Run file | Prompt fingerprint |
|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | Llama-3.2-3B-Instruct + LoRA (r=64), merged, GGUF Q8_0, training-format chat template | yes | standard | qa | 5 | 6180 | qa_nativrag-finetuned.json | c96eff5aa1da (†) |
| Base + RAG | Ollama llama3.2 (Llama-3.2-3B-Instruct, Q4_K_M, stock chat template) | yes | no-language-list | qa | 5 | 6180 | qa_llama3.2_no-language-list.json | 6271584d2f83 |
| Fine-tuned, no RAG | Llama-3.2-3B-Instruct + LoRA (r=64), merged, GGUF Q8_0, training-format chat template | no | no-rag | - | - | 6180 | norag_nativrag-finetuned.json | fdd8be856692 |
| Base, no RAG | Ollama llama3.2 (Llama-3.2-3B-Instruct, Q4_K_M, stock chat template) | no | no-rag | - | - | 6180 | norag_llama3.2.json | fdd8be856692 |

## Table 2. Overall scores, all metrics

Mean over all test questions. Scores are 0-1; higher is better.

| Run | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|
| Fine-tuned + RAG | 6180 | 0.7445 | 0.7315 | 0.7363 | 0.1291 | 0.3054 |
| Base + RAG | 6180 | 0.6093 | 0.6961 | 0.6482 | 0.0268 | 0.1377 |
| Fine-tuned, no RAG | 6180 | 0.7144 | 0.6978 | 0.7045 | 0.0392 | 0.2287 |
| Base, no RAG | 6180 | 0.5855 | 0.6891 | 0.6318 | 0.0107 | 0.1157 |

## Table 3. Scores by country, all metrics

Mean over the questions of each country. The last column is a bootstrap 95% confidence interval for the mean BERT-F1.

| Run | Country | Language | N | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | BERT-F1 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | Bangladesh | English | 1113 | 0.7688 | 0.7465 | 0.7565 | 0.1646 | 0.3729 | [0.7508, 0.7626] |
| Fine-tuned + RAG | India | Hindi | 2745 | 0.7166 | 0.7196 | 0.7160 | 0.0848 | 0.2321 | [0.7125, 0.7196] |
| Fine-tuned + RAG | Qatar | English | 2322 | 0.7657 | 0.7384 | 0.7507 | 0.1644 | 0.3596 | [0.7464, 0.7549] |
| Base + RAG | Bangladesh | English | 1113 | 0.6094 | 0.6889 | 0.6458 | 0.0291 | 0.1235 | [0.6421, 0.6494] |
| Base + RAG | India | Hindi | 2745 | 0.6049 | 0.6984 | 0.6460 | 0.0243 | 0.1392 | [0.6431, 0.6488] |
| Base + RAG | Qatar | English | 2322 | 0.6143 | 0.6968 | 0.6520 | 0.0285 | 0.1427 | [0.6496, 0.6543] |
| Fine-tuned, no RAG | Bangladesh | English | 1113 | 0.7324 | 0.7047 | 0.7173 | 0.0399 | 0.2749 | [0.7143, 0.7202] |
| Fine-tuned, no RAG | India | Hindi | 2745 | 0.6923 | 0.6936 | 0.6910 | 0.0386 | 0.1792 | [0.6884, 0.6938] |
| Fine-tuned, no RAG | Qatar | English | 2322 | 0.7319 | 0.6994 | 0.7142 | 0.0397 | 0.2652 | [0.7120, 0.7164] |
| Base, no RAG | Bangladesh | English | 1113 | 0.6093 | 0.7061 | 0.6536 | 0.0129 | 0.1326 | [0.6518, 0.6554] |
| Base, no RAG | India | Hindi | 2745 | 0.5560 | 0.6686 | 0.6052 | 0.0083 | 0.0906 | [0.6027, 0.6075] |
| Base, no RAG | Qatar | English | 2322 | 0.6089 | 0.7051 | 0.6529 | 0.0126 | 0.1374 | [0.6515, 0.6543] |

## Table 4. Score distribution, overall

Per-question scores over all test questions: mean with a bootstrap 95% CI, standard deviation, median, quartiles, minimum and maximum.

| Run | Metric | Mean | 95% CI of mean | Std | Median | P25 | P75 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | BERT-P | 0.7445 | [0.7418, 0.7470] | 0.1082 | 0.7275 | 0.6807 | 0.7849 | 0.2557 | 1.0000 |
| Fine-tuned + RAG | BERT-R | 0.7315 | [0.7289, 0.7341] | 0.1047 | 0.7083 | 0.6686 | 0.7588 | 0.4582 | 1.0000 |
| Fine-tuned + RAG | BERT-F1 | 0.7363 | [0.7338, 0.7389] | 0.1016 | 0.7156 | 0.6774 | 0.7625 | 0.3656 | 1.0000 |
| Fine-tuned + RAG | BLEU | 0.1291 | [0.1226, 0.1355] | 0.2721 | 0.0260 | 0.0115 | 0.0611 | 0.0000 | 1.0000 |
| Fine-tuned + RAG | ROUGE-1 | 0.3054 | [0.2988, 0.3116] | 0.2570 | 0.2500 | 0.1538 | 0.3579 | 0.0000 | 1.0000 |
| Base + RAG | BERT-P | 0.6093 | [0.6074, 0.6112] | 0.0752 | 0.6139 | 0.5652 | 0.6527 | 0.3258 | 1.0000 |
| Base + RAG | BERT-R | 0.6961 | [0.6945, 0.6978] | 0.0684 | 0.6925 | 0.6498 | 0.7342 | 0.4579 | 1.0000 |
| Base + RAG | BERT-F1 | 0.6482 | [0.6466, 0.6499] | 0.0659 | 0.6508 | 0.6057 | 0.6868 | 0.4068 | 1.0000 |
| Base + RAG | BLEU | 0.0268 | [0.0254, 0.0283] | 0.0571 | 0.0090 | 0.0029 | 0.0245 | 0.0000 | 1.0000 |
| Base + RAG | ROUGE-1 | 0.1377 | [0.1346, 0.1407] | 0.1219 | 0.1293 | 0.0248 | 0.2041 | 0.0000 | 1.0000 |
| Fine-tuned, no RAG | BERT-P | 0.7144 | [0.7123, 0.7164] | 0.0789 | 0.7197 | 0.6728 | 0.7601 | 0.2967 | 1.0000 |
| Fine-tuned, no RAG | BERT-R | 0.6978 | [0.6962, 0.6994] | 0.0649 | 0.6941 | 0.6582 | 0.7346 | 0.4534 | 1.0000 |
| Fine-tuned, no RAG | BERT-F1 | 0.7045 | [0.7029, 0.7061] | 0.0651 | 0.7060 | 0.6685 | 0.7414 | 0.4120 | 1.0000 |
| Fine-tuned, no RAG | BLEU | 0.0392 | [0.0374, 0.0412] | 0.0760 | 0.0225 | 0.0090 | 0.0433 | 0.0000 | 1.0000 |
| Fine-tuned, no RAG | ROUGE-1 | 0.2287 | [0.2253, 0.2323] | 0.1460 | 0.2295 | 0.1333 | 0.3158 | 0.0000 | 1.0000 |
| Base, no RAG | BERT-P | 0.5855 | [0.5838, 0.5871] | 0.0670 | 0.5992 | 0.5626 | 0.6272 | 0.2930 | 0.8630 |
| Base, no RAG | BERT-R | 0.6891 | [0.6879, 0.6903] | 0.0477 | 0.6931 | 0.6618 | 0.7210 | 0.4839 | 0.8498 |
| Base, no RAG | BERT-F1 | 0.6318 | [0.6304, 0.6332] | 0.0554 | 0.6432 | 0.6108 | 0.6667 | 0.3784 | 0.8195 |
| Base, no RAG | BLEU | 0.0107 | [0.0104, 0.0111] | 0.0122 | 0.0076 | 0.0040 | 0.0136 | 0.0000 | 0.2782 |
| Base, no RAG | ROUGE-1 | 0.1157 | [0.1140, 0.1175] | 0.0734 | 0.1164 | 0.0649 | 0.1610 | 0.0000 | 0.6250 |

## Table 5. Retrieval split: was the reference answer in the retrieved documents?

Runs with retrieval only. 'yes' = the reference answer text appears verbatim in one of the 5 retrieved documents, so the model can copy it; scores in that group are much higher.

| Run | Scope | Reference in retrieved docs | N | Share of questions | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | Overall | yes | 1054 | 17.1% | 0.8409 | 0.8556 | 0.8463 | 0.4859 | 0.5902 |
| Fine-tuned + RAG | Overall | no | 5126 | 82.9% | 0.7246 | 0.7060 | 0.7137 | 0.0557 | 0.2468 |
| Fine-tuned + RAG | Bangladesh | yes | 209 | 18.8% | 0.8998 | 0.8925 | 0.8951 | 0.6170 | 0.7297 |
| Fine-tuned + RAG | Bangladesh | no | 904 | 81.2% | 0.7385 | 0.7128 | 0.7244 | 0.0601 | 0.2905 |
| Fine-tuned + RAG | India | yes | 437 | 15.9% | 0.7568 | 0.8019 | 0.7761 | 0.2783 | 0.3858 |
| Fine-tuned + RAG | India | no | 2308 | 84.1% | 0.7090 | 0.7040 | 0.7046 | 0.0481 | 0.2029 |
| Fine-tuned + RAG | Qatar | yes | 408 | 17.6% | 0.9008 | 0.8942 | 0.8965 | 0.6411 | 0.7376 |
| Fine-tuned + RAG | Qatar | no | 1914 | 82.4% | 0.7369 | 0.7052 | 0.7196 | 0.0628 | 0.2791 |
| Base + RAG | Overall | yes | 1054 | 17.1% | 0.6237 | 0.7521 | 0.6797 | 0.0718 | 0.1983 |
| Base + RAG | Overall | no | 5126 | 82.9% | 0.6063 | 0.6846 | 0.6417 | 0.0175 | 0.1252 |
| Base + RAG | Bangladesh | yes | 208 | 18.7% | 0.6514 | 0.7635 | 0.7017 | 0.0913 | 0.2312 |
| Base + RAG | Bangladesh | no | 905 | 81.3% | 0.5998 | 0.6717 | 0.6329 | 0.0148 | 0.0988 |
| Base + RAG | India | yes | 438 | 16.0% | 0.5836 | 0.7310 | 0.6462 | 0.0488 | 0.1448 |
| Base + RAG | India | no | 2307 | 84.0% | 0.6090 | 0.6922 | 0.6459 | 0.0197 | 0.1381 |
| Base + RAG | Qatar | yes | 408 | 17.6% | 0.6525 | 0.7688 | 0.7045 | 0.0866 | 0.2389 |
| Base + RAG | Qatar | no | 1914 | 82.4% | 0.6062 | 0.6815 | 0.6408 | 0.0162 | 0.1222 |

## Table 6. Output behaviour: length, token cap and language

Lengths are in characters. 'Median answer / reference' is the ratio of the two medians. 'Same language' = the answer is written in the same script (Latin, Devanagari or Bengali) as the question.

| Run | Scope | N | Empty | Cut at 512-token cap | Same language as question | Wrong-language answers | Mean answer chars | Median answer chars | Median reference chars | Median answer / reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned + RAG | Overall | 6180 | 0 | 90 (1.5%) | 99.7% | 19 | 170 | 157 | 225 | 0.7x |
| Fine-tuned + RAG | Bangladesh | 1113 | 0 | 6 (0.5%) | 100.0% | 0 | 213 | 211 | 266 | 0.8x |
| Fine-tuned + RAG | India | 2745 | 0 | 80 (2.9%) | 99.3% | 19 | 138 | 84 | 82 | 1.0x |
| Fine-tuned + RAG | Qatar | 2322 | 0 | 4 (0.2%) | 100.0% | 0 | 187 | 191 | 250 | 0.8x |
| Base + RAG | Overall | 6180 | 0 | 1353 (21.9%) | 84.4% | 961 | 941 | 977 | 225 | 4.3x |
| Base + RAG | Bangladesh | 1113 | 0 | 200 (18.0%) | 63.1% | 411 | 1188 | 1046 | 266 | 3.9x |
| Base + RAG | India | 2745 | 0 | 907 (33.0%) | 99.8% | 5 | 656 | 795 | 82 | 9.7x |
| Base + RAG | Qatar | 2322 | 0 | 246 (10.6%) | 76.5% | 545 | 1158 | 1094 | 250 | 4.4x |
| Fine-tuned, no RAG | Overall | 6180 | 0 | 184 (3.0%) | 99.9% | 6 | 190 | 156 | 225 | 0.7x |
| Fine-tuned, no RAG | Bangladesh | 1113 | 0 | 18 (1.6%) | 100.0% | 0 | 240 | 219 | 266 | 0.8x |
| Fine-tuned, no RAG | India | 2745 | 0 | 144 (5.2%) | 99.8% | 6 | 160 | 86 | 82 | 1.0x |
| Fine-tuned, no RAG | Qatar | 2322 | 0 | 22 (0.9%) | 100.0% | 0 | 202 | 188 | 250 | 0.8x |
| Base, no RAG | Overall | 6180 | 0 | 2757 (44.6%) | 100.0% | 0 | 1435 | 1062 | 225 | 4.7x |
| Base, no RAG | Bangladesh | 1113 | 0 | 383 (34.4%) | 100.0% | 0 | 1960 | 2088 | 266 | 7.8x |
| Base, no RAG | India | 2745 | 0 | 1856 (67.6%) | 100.0% | 0 | 941 | 1000 | 82 | 12.2x |
| Base, no RAG | Qatar | 2322 | 0 | 518 (22.3%) | 100.0% | 0 | 1768 | 1814 | 250 | 7.3x |

## Table 7. Language mismatches: question script -> answer script

Answers whose script differs from the question's, all test questions. Scripts: latin (English), hindi (Devanagari), bengali.

| Run | Question script | Answer script | Answers | Share of the run's answers |
|---|---|---|---|---|
| Fine-tuned + RAG | hindi | latin | 19 | 0.3% |
| Base + RAG | latin | hindi | 942 | 15.2% |
| Base + RAG | latin | bengali | 14 | 0.2% |
| Base + RAG | hindi | bengali | 5 | 0.1% |
| Fine-tuned, no RAG | hindi | latin | 6 | 0.1% |
| Base, no RAG | - | - | 0 | 0.0% |

## Table 8. Paired differences between runs, overall, all metrics

A minus B over the same questions, with a paired bootstrap 95% CI in brackets; * = the interval excludes 0. The last three columns count questions where A, B or neither has the higher BERT-F1.

| Contrast (A - B) | A | B | N | Δ BERT-P | Δ BERT-R | Δ BERT-F1 | Δ BLEU | Δ ROUGE-1 | A better (BERT-F1) | B better (BERT-F1) | Tied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fine-tuning effect, with RAG | Fine-tuned + RAG | Base + RAG | 6180 | +0.1352 [+0.1324, +0.1379]* | +0.0354 [+0.0330, +0.0377]* | +0.0881 [+0.0856, +0.0905]* | +0.1023 [+0.0959, +0.1084]* | +0.1677 [+0.1614, +0.1733]* | 5286 (85.5%) | 882 (14.3%) | 12 (0.2%) |
| Fine-tuning effect, no RAG | Fine-tuned, no RAG | Base, no RAG | 6180 | +0.1290 [+0.1270, +0.1309]* | +0.0087 [+0.0072, +0.0103]* | +0.0727 [+0.0710, +0.0744]* | +0.0285 [+0.0267, +0.0304]* | +0.1130 [+0.1095, +0.1163]* | 5567 (90.1%) | 612 (9.9%) | 1 (0.0%) |
| RAG effect, fine-tuned model | Fine-tuned + RAG | Fine-tuned, no RAG | 6180 | +0.0300 [+0.0274, +0.0327]* | +0.0337 [+0.0313, +0.0361]* | +0.0319 [+0.0294, +0.0343]* | +0.0899 [+0.0833, +0.0962]* | +0.0766 [+0.0707, +0.0827]* | 3579 (57.9%) | 2569 (41.6%) | 32 (0.5%) |
| RAG effect, base model | Base + RAG | Base, no RAG | 6180 | +0.0238 [+0.0220, +0.0255]* | +0.0070 [+0.0053, +0.0087]* | +0.0164 [+0.0148, +0.0180]* | +0.0160 [+0.0146, +0.0175]* | +0.0219 [+0.0189, +0.0246]* | 3724 (60.3%) | 2456 (39.7%) | 0 (0.0%) |

## Table 9. Paired differences by country, all metrics

As table 8, within each country.

| Contrast (A - B) | Country | N | Δ BERT-P | Δ BERT-R | Δ BERT-F1 | Δ BLEU | Δ ROUGE-1 | A better (BERT-F1) | B better (BERT-F1) | Tied |
|---|---|---|---|---|---|---|---|---|---|---|
| Fine-tuning effect, with RAG | Bangladesh | 1113 | +0.1593 [+0.1536, +0.1651]* | +0.0577 [+0.0521, +0.0630]* | +0.1107 [+0.1054, +0.1161]* | +0.1356 [+0.1192, +0.1520]* | +0.2494 [+0.2359, +0.2631]* | 1036 (93.1%) | 76 (6.8%) | 1 (0.1%) |
| Fine-tuning effect, with RAG | India | 2745 | +0.1117 [+0.1075, +0.1160]* | +0.0212 [+0.0178, +0.0245]* | +0.0700 [+0.0663, +0.0739]* | +0.0604 [+0.0536, +0.0679]* | +0.0929 [+0.0852, +0.1011]* | 2170 (79.1%) | 565 (20.6%) | 10 (0.4%) |
| Fine-tuning effect, with RAG | Qatar | 2322 | +0.1514 [+0.1471, +0.1556]* | +0.0416 [+0.0378, +0.0454]* | +0.0987 [+0.0948, +0.1026]* | +0.1359 [+0.1251, +0.1476]* | +0.2169 [+0.2075, +0.2267]* | 2080 (89.6%) | 241 (10.4%) | 1 (0.0%) |
| Fine-tuning effect, no RAG | Bangladesh | 1113 | +0.1232 [+0.1195, +0.1267]* | -0.0014 [-0.0041, +0.0011] | +0.0637 [+0.0608, +0.0664]* | +0.0270 [+0.0248, +0.0292]* | +0.1423 [+0.1363, +0.1485]* | 1037 (93.2%) | 76 (6.8%) | 0 (0.0%) |
| Fine-tuning effect, no RAG | India | 2745 | +0.1363 [+0.1328, +0.1400]* | +0.0250 [+0.0223, +0.0277]* | +0.0858 [+0.0827, +0.0890]* | +0.0304 [+0.0268, +0.0342]* | +0.0886 [+0.0827, +0.0941]* | 2436 (88.7%) | 308 (11.2%) | 1 (0.0%) |
| Fine-tuning effect, no RAG | Qatar | 2322 | +0.1231 [+0.1203, +0.1257]* | -0.0057 [-0.0079, -0.0035]* | +0.0614 [+0.0591, +0.0636]* | +0.0271 [+0.0250, +0.0293]* | +0.1278 [+0.1227, +0.1328]* | 2094 (90.2%) | 228 (9.8%) | 0 (0.0%) |
| RAG effect, fine-tuned model | Bangladesh | 1113 | +0.0363 [+0.0301, +0.0426]* | +0.0418 [+0.0358, +0.0483]* | +0.0392 [+0.0334, +0.0454]* | +0.1248 [+0.1082, +0.1437]* | +0.0981 [+0.0834, +0.1134]* | 650 (58.4%) | 459 (41.2%) | 4 (0.4%) |
| RAG effect, fine-tuned model | India | 2745 | +0.0243 [+0.0204, +0.0285]* | +0.0260 [+0.0226, +0.0296]* | +0.0250 [+0.0214, +0.0288]* | +0.0462 [+0.0391, +0.0537]* | +0.0528 [+0.0443, +0.0614]* | 1602 (58.4%) | 1121 (40.8%) | 22 (0.8%) |
| RAG effect, fine-tuned model | Qatar | 2322 | +0.0338 [+0.0295, +0.0382]* | +0.0390 [+0.0344, +0.0435]* | +0.0364 [+0.0322, +0.0407]* | +0.1247 [+0.1122, +0.1374]* | +0.0945 [+0.0838, +0.1051]* | 1327 (57.1%) | 989 (42.6%) | 6 (0.3%) |
| RAG effect, base model | Bangladesh | 1113 | +0.0002 [-0.0035, +0.0037] | -0.0173 [-0.0215, -0.0129]* | -0.0078 [-0.0115, -0.0042]* | +0.0162 [+0.0124, +0.0203]* | -0.0091 [-0.0165, -0.0014]* | 491 (44.1%) | 622 (55.9%) | 0 (0.0%) |
| RAG effect, base model | India | 2745 | +0.0489 [+0.0461, +0.0516]* | +0.0298 [+0.0275, +0.0321]* | +0.0408 [+0.0385, +0.0431]* | +0.0161 [+0.0141, +0.0181]* | +0.0485 [+0.0449, +0.0522]* | 2050 (74.7%) | 695 (25.3%) | 0 (0.0%) |
| RAG effect, base model | Qatar | 2322 | +0.0054 [+0.0031, +0.0080]* | -0.0083 [-0.0112, -0.0056]* | -0.0009 [-0.0033, +0.0015] | +0.0159 [+0.0138, +0.0181]* | +0.0054 [+0.0009, +0.0102]* | 1183 (50.9%) | 1139 (49.1%) | 0 (0.0%) |

## Table 10. Per-question winner among the four runs (highest BERT-F1)

Number of questions on which each run has the highest BERT-F1 of the four. Exact ties count for every tied run, so shares can add up to slightly more than 100%.

| Scope | Questions | Fine-tuned + RAG | Base + RAG | Fine-tuned, no RAG | Base, no RAG |
|---|---|---|---|---|---|
| Overall | 6180 | 3314 (53.6%) | 422 (6.8%) | 2375 (38.4%) | 106 (1.7%) |
| Bangladesh | 1113 | 626 (56.2%) | 28 (2.5%) | 449 (40.3%) | 15 (1.3%) |
| India | 2745 | 1438 (52.4%) | 292 (10.6%) | 998 (36.4%) | 43 (1.6%) |
| Qatar | 2322 | 1250 (53.8%) | 102 (4.4%) | 928 (40.0%) | 48 (2.1%) |

## Notes

1. Scores are on a 0-1 scale, higher is better. BERT-P/R/F1 use bert-base-multilingual-cased; BLEU is sentence-level (sacreBLEU, smoothed) and ROUGE-1 is F1, both with Unicode-aware tokenization (so Hindi is handled), each averaged over questions.
2. Confidence intervals are bootstrap 95% intervals over test questions (2000 resamples, seed 0); differences use a paired bootstrap. They cover which questions were sampled, not run-to-run randomness from temperature 0.3: there is one run per cell.
3. In paired tables the difference is A minus B and * marks an interval that excludes 0.
4. Same language = the answer is written in the same script as the question (Latin, Devanagari or Bengali); it is a script check, not a language detector.
5. 'Cut at 512-token cap' counts answers that reached the 512 new-token limit; the limit is the same for every run.
6. The runs differ by more than the weights: the fine-tuned model uses the standard RAG prompt it was trained on, base + RAG uses the 'no-language-list' variant (with the standard prompt it answered English questions in Bengali), and the base model is Q4_K_M with Ollama's stock template while the fine-tuned model is Q8_0 with the training-format template. Part of the fine-tuning effect is answer style (brevity) and language discipline, not only knowledge.
7. Fine-tuned + RAG was generated sequentially on an RTX 3080 Ti; the other three runs on an RTX A4000 with 8 parallel requests. The pipeline logic is the same; hardware does not change the scores beyond sampling randomness.
