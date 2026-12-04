# Output comparison: four approaches against the reference answers

15 test questions (5 each for Qatar, India and Bangladesh) x 4 approaches = 60 comparisons. 5 questions per country drawn at random with seed 42 (Python random.Random('<seed>:<country>')) from the test questions present in all four runs; not hand-picked and not re-drawn.

15 examples illustrate behaviour; they are not a statistical sample. Compare the 'examples' and 'full_test_set' rows of the summary to see how typical they are. Base + RAG uses the 'no-language-list' prompt.

Answers are shortened to 500 characters in this file (`… [+N chars]` marks the cut); the JSON and CSV hold the full text. Scores are 0-1; higher is better.

## Summary: mean scores

Means over these examples, next to the means over all 6,180 test questions for context.

| Approach | Scope | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 |
|---|---|---|---|---|---|---|
| Fine-tuned + RAG | 15 examples | 0.7461 | 0.7432 | 0.7440 | 0.1494 | 0.3491 |
| Fine-tuned + RAG | full test set | 0.7445 | 0.7315 | 0.7363 | 0.1291 | 0.3054 |
| Base + RAG | 15 examples | 0.6412 | 0.7294 | 0.6814 | 0.0340 | 0.1568 |
| Base + RAG | full test set | 0.6093 | 0.6961 | 0.6482 | 0.0268 | 0.1377 |
| Fine-tuned, no RAG | 15 examples | 0.7397 | 0.7125 | 0.7253 | 0.0443 | 0.2483 |
| Fine-tuned, no RAG | full test set | 0.7144 | 0.6978 | 0.7045 | 0.0392 | 0.2287 |
| Base, no RAG | 15 examples | 0.6104 | 0.7041 | 0.6535 | 0.0164 | 0.1395 |
| Base, no RAG | full test set | 0.5855 | 0.6891 | 0.6318 | 0.0107 | 0.1157 |

## Qatar (English)

### Example qatar-1  (data_id `ef6915bd55fdd8d57d787964d41c8567`, category: general)

**Question:** Which countries wear shalwar kameez?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | The shalwar-kameez is widely-worn by men and women in Pakistan, and is the country's national dress. It is also widely worn by men in Afghanistan, by women and some men in the Punjab region of India, from which it has been adopted by women throughout India, and more generally in South Asia. | — | — | — | — | — | |
| **Fine-tuned + RAG** | The salwar (also spelt shalwar) kameez, popularly known as the Punjabi suit, is the traditional dress of women in the Punjab region of northwestern India and eastern Pakistan. The outfit comprises a pair of trousers (salwar) and a tunic (kameez) that is usually paired with a scarf (dupatta). | 0.7242 | 0.7563 | 0.7399 | 0.1008 | 0.3495 |  |
| **Base + RAG** | According to Document 1, the countries that wear shalwar kameez are:<br><br>1. Pakistan<br>2. Afghanistan<br>3. Some men in the Punjab region of India<br><br>Note that the Punjab region in India is not the entire country, but a specific region where the shalwar kameez is a traditional dress.<br><br>Document 4 confirms that the salwar kameez is the traditional dress of women in the Punjab region of northwestern India and eastern Pakistan.<br><br>Document 5 does not mention the shalwar kameez, but rather describes the traditio … [+119 chars] | 0.7232 | 0.7565 | 0.7395 | 0.1110 | 0.3457 |  |
| **Fine-tuned, no RAG** | The shalwar kameez is a traditional garment in South Asia, especially in the Indian subcontinent, Pakistan, Bangladesh, and Afghanistan. | 0.8303 | 0.7555 | 0.7911 | 0.0330 | 0.3243 |  |
| **Base, no RAG** | The shalwar kameez is a traditional garment that originated in the Indian subcontinent, and it is commonly worn in several countries in the region. Here are some countries where shalwar kameez is a popular and traditional attire:<br><br>1. **Pakistan**: Shalwar kameez is an integral part of Pakistani culture, and it is often worn on formal and informal occasions alike. The traditional Pakistani shalwar kameez is typically made of cotton or silk and features intricate embroidery and other decorative el … [+1137 chars] | 0.6608 | 0.7677 | 0.7103 | 0.0300 | 0.2056 |  |

### Example qatar-2  (data_id `8b27d2ea226c64de62ceb9f3105bf0ea`, category: food_drinks)

**Question:** Which city is known as the city of biryani in India?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | Hyderabad's love for Biryani is unmatched, with the city ordering a whopping 13 million biryanis in the past 12 months. With the city making 1 in 5 biryani orders in India, Hyderabad has been crowned as India's biryani capital. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Hyderabad is famous for its flavorful and aromatic Hyderabadi biryani, while Lucknow is known for its Awadhi biryani, characterized by delicate flavors and aromatic spices. | 0.6641 | 0.6775 | 0.6707 | 0.0119 | 0.1515 |  |
| **Base + RAG** | बिरयानी के लिए सबसे प्रसिद्ध शहर भारत में हैदराबाद है, जहां हैदराबादी बिरयानी के लिए जाना जाता है। लखनऊ भी अपनी अद्वितीय अवादी बिरयानी के लिए प्रसिद्ध है, जो अपने सुगंधित मसालों और स्वाद के लिए जानी जाती है।<br><br>हालांकि, अगर हम ब्रिटिश भारतीय बिरयानी की बात करते हैं, तो दिल्ली भी एक प्रमुख शहर है जहां इसे बहुत पसंद किया जाता है।<br><br>यह ध्यान रखना महत्वपूर्ण है कि बिरयानी की पसंद व्यक्तिगत होती है और विभिन्न शहरों में इसकी विशिष्टता हो सकती है। | 0.6175 | 0.6530 | 0.6348 | 0.0000 | 0.0000 | different language from question |
| **Fine-tuned, no RAG** | Hyderabad is the city of biryani. | 0.7845 | 0.6729 | 0.7244 | 0.0006 | 0.2128 |  |
| **Base, no RAG** | The city known as the "City of Biryani" in India is Hyderabad. Hyderabad, the capital of the Indian state of Telangana, is famous for its rich culinary heritage, particularly its biryani. The city's unique blend of Mughal, Hyderabadi, and Indian cuisines has made it a hub for biryani enthusiasts.<br><br>Hyderabadi biryani is a type of mixed rice dish that is cooked in a sealed pot called a "dum" or "handi." The dish is made with a combination of basmati rice, marinated meat or vegetables, and a blend … [+568 chars] | 0.6401 | 0.7217 | 0.6785 | 0.0114 | 0.2155 |  |

### Example qatar-3  (data_id `318aed880321bb7eb281040f6f0afae0`, category: plants)

**Question:** What is the response to salinity?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | In response to salinity stress, glycine betaine is synthesized in many plants to alleviate the adverse effects of salt stress to maintain the osmotic status of the cell. Glycine betaine is studied broadly by modifying its metabolic pathways through transgenic approaches. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Under salt stress, ion imbalance and water deficiency in the plant cell cause osmotic stress. This results in multiple transient biophysical changes, such as the reduction in cell turgor pressure, shrinkage of the plasma membrane, and physical alteration of the cell wall [4]. | 0.7129 | 0.7025 | 0.7076 | 0.0497 | 0.2857 |  |
| **Base + RAG** | Based on the provided reference documents, I can provide a comprehensive answer to your questions about how plants respond to salinity.<br><br>**How do plants respond to high salinity?**<br><br>According to Document 1, when plants are exposed to high salinity, they accumulate compatible solutes and redistribute ions, which enables them to acclimate to a low soil water potential. Additionally, the endogenous abscisic acid (ABA) content increases, followed by changes in principle genetic expression in salt st … [+1680 chars] | 0.6143 | 0.6956 | 0.6524 | 0.0092 | 0.1337 |  |
| **Fine-tuned, no RAG** | The response of plants to salinity is a complex process that involves several physiological and biochemical changes. These changes can be broadly categorized into three main types: osmotic, ionic, and hormonal responses. | 0.6893 | 0.6768 | 0.6830 | 0.0303 | 0.2466 |  |
| **Base, no RAG** | The response to salinity varies depending on the organism, ecosystem, and environment. Here are some general responses to salinity:<br><br>**Plant Response:**<br><br>1. **Salt Tolerance:** Some plants have evolved to tolerate high salt concentrations, such as succulents and halophytes (salt-tolerant plants). These plants have developed specialized roots, leaves, or stems that can excrete excess salt or store it in specialized cells.<br>2. **Salt Exclusion:** Some plants, like most crops, are sensitive to high … [+1859 chars] | 0.5646 | 0.6571 | 0.6073 | 0.0065 | 0.0874 |  |

### Example qatar-4  (data_id `fd6b427a0ad356a6db4bb61fa65e04ba`, category: food_drinks)

**Question:** What is the meaning of Asian cuisine?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | Asian cuisine is a diverse and complex cuisine that encompasses a wide range of culinary traditions from various regions of Asia. Asian cuisine is known for its bold and complex flavors, which are created through the use of a range of herbs, spices, and other ingredients. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Asian cuisine encompasses a wide variety of culinary traditions that are found in the Asian continent. It is characterized by the use of ingredients such as soy sauce, ginger, garlic, sesame oil, and chili peppers. | 0.8367 | 0.8323 | 0.8345 | 0.0797 | 0.4198 |  |
| **Base + RAG** | The meaning of Asian cuisine is a type of food that is cooked in a specific way based on the culture's ingredients, region, and traditions. Asian cuisine encompasses a diverse range of flavors, ingredients, and cooking methods, and can include dishes such as sushi, sashimi, and various types of chutneys.<br><br>In the context of Bangladesh, specifically, Bangladeshi cuisine is a type of Asian cuisine that is characterized by its use of spices, herbs, and other ingredients such as fish, meat, and veget … [+411 chars] | 0.7504 | 0.8542 | 0.7990 | 0.1008 | 0.3795 |  |
| **Fine-tuned, no RAG** | Asian cuisine refers to the diverse and varied culinary traditions of the Asian continent, which includes East Asia, Southeast Asia, South Asia, Central Asia, and the Pacific Islands. | 0.8005 | 0.7615 | 0.7806 | 0.0289 | 0.3243 |  |
| **Base, no RAG** | Asian cuisine refers to the diverse and rich culinary traditions found in various countries across Asia. It encompasses a wide range of flavors, ingredients, cooking techniques, and presentation styles that are unique to each region.<br><br>Asian cuisine is characterized by the use of various ingredients such as soy sauce, ginger, garlic, chili peppers, and fermented foods like kimchi and miso, which are often used to add depth and umami flavor to dishes. The cuisine also makes use of a variety of coo … [+1860 chars] | 0.6585 | 0.8193 | 0.7301 | 0.0449 | 0.1912 |  |

### Example qatar-5  (data_id `652abc29ad58d3e76038130db48f7a0d`, category: food_drinks)

**Question:** What happened to Damascus?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | Damascus retreated to the status of a provincial town, subjected to punishments by the new dynasty for its numerous revolts. Umayyad buildings were sacked and the city's fortifications dismantled. As trade routes changed, Damascus also lost much of its economic prominence. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Damascus was besieged by the Crusaders in 1148, and the city was eventually captured by the Mamluks in 1260. The city was then ruled by the Mamluks until the Ottoman Empire conquered it in 1517. | 0.7030 | 0.6830 | 0.6929 | 0.0440 | 0.1818 |  |
| **Base + RAG** | Damascus के बारे में कोई विशिष्ट जानकारी नहीं है कि क्या यह किसी विशेष खाद्य पदार्थ के लिए प्रसिद्ध है। हालांकि, यह एक महत्वपूर्ण सांस्कृतिक और व्यापारिक केंद्र था जो अपने स्थानीय और विशिष्ट भोजन के लिए जाना जाता था। <br><br> Damascus के लिए कोई विशिष्ट खाद्य पदार्थ या विशेषता की जानकारी नहीं है। | 0.6398 | 0.6401 | 0.6400 | 0.0082 | 0.0421 | different language from question |
| **Fine-tuned, no RAG** | Damascus was besieged by the Crusaders in 1148, and the city was eventually captured. The Crusaders destroyed the city in 1148 and it was later rebuilt. The city was again besieged by the Mamluks in 1260, and the city was eventually captured. The city was again besieged by the Mamluks in 1260, and the city was eventually captured. | 0.6648 | 0.6584 | 0.6616 | 0.0319 | 0.1400 |  |
| **Base, no RAG** | Damascus, the capital city of Syria, has a rich and complex history that spans over 11,000 years. The city has been an important center of trade, culture, and politics in the region, and it has been influenced by various civilizations throughout its history.<br><br>In ancient times, Damascus was a major city in the ancient Near East, and it was an important center of the Aramaic language and culture. The city was conquered by the Assyrians in the 8th century BC, and later by the Babylonians, the Persi … [+1898 chars] | 0.6265 | 0.6843 | 0.6541 | 0.0081 | 0.0788 | cut at 512-token cap |


## India (Hindi)

### Example india-1  (data_id `afa7206b782b274295c92ac3db7b7a07`, category: literature)

**Question:** भारत ने विज्ञान और प्रौद्योगिकी में कैसे योगदान दिया?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | यह स्पष्ट ही है कि भारत ने विज्ञान और प्रौद्योगिकी के क्षेत्र में उल्लेखनीय प्रगति की है। भारत में बहुत सी नई विधियों, उत्पादों और उत्तम कोटि के सामान का निर्माण हुआ है। भारत ने अन्तरिक्ष अनुसंधान, और आणविक ऊर्जा जैसे विज्ञान और प्रौद्योगिकी के महत्त्वपूर्ण क्षेत्रों में बहुत तेजी से प्रगति की है। | — | — | — | — | — | |
| **Fine-tuned + RAG** | भारतीय विज्ञान और प्रौद्योगिकी का एक लंबा इतिहास है, जो 2000 वर्षों से जारी है। भारतीय वैज्ञानिकों ने विभिन्न क्षेत्रों में महत्वपूर्ण योगदान दिया है, जिसमें खगोल विज्ञान, जीव विज्ञान, रसायन विज्ञान, भौतिकी और गणित शामिल हैं। | 0.7556 | 0.7361 | 0.7457 | 0.0374 | 0.2857 |  |
| **Base + RAG** | भारत ने विज्ञान और प्रौद्योगिकी में एक महत्वपूर्ण योगदान दिया है। भारतीय संस्कृति में विज्ञान और प्रौद्योगिकी के विकास के लिए एक लंबी परंपरा है। <br><br>विज्ञान में भारत का सबसे बड़ा योगदान दशमलव प्रणाली, शून्य के आविष्कार, गणित, व्याकरण, आयुर्वेद, खगोल विज्ञान और योग के मूलभूत तत्वों में है। ये योगदान भारतीय संस्कृति के विकास में महत्वपूर्ण भूमिका निभाते हैं।<br><br>प्रौद्योगिकी में भारत का योगदान भी महत्वपूर्ण है। भारतीय प्रौद्योगिकी की दिशा में कई महत्वपूर्ण योगदान हैं, जिनमें से कुछ प्रमुख हैं:<br><br>1.  **द … [+493 chars] | 0.6546 | 0.7393 | 0.6944 | 0.0476 | 0.2673 | cut at 512-token cap |
| **Fine-tuned, no RAG** | भारत ने विज्ञान और प्रौद्योगिकी के क्षेत्र में महत्वपूर्ण योगदान दिया है। भारतीय वैज्ञानिकों ने विभिन्न क्षेत्रों में महत्वपूर्ण खोजें की हैं, जैसे कि कंप्यूटर विज्ञान, जैव विज्ञान, भौतिकी और रसायन विज्ञान। | 0.7944 | 0.7611 | 0.7774 | 0.1318 | 0.3953 |  |
| **Base, no RAG** | भारत ने विज्ञान और प्रौद्योगिकी में एक महत्वपूर्ण योगदान दिया है, जो देश की विकास की दिशा में एक महत्वपूर्ण भूमिका निभाता है। यहाँ कुछ प्रमुख तरीके हैं जिनसे भारत ने विज्ञान और प्रौद्योगिकी में योगदान दिया है:<br><br>1. **राष्ट्रीय विज्ञान केंद्र (नेसी)**: भारत ने 1960 के दशक में राष्ट्रीय विज्ञान केंद्र (नेसी) की स्थापना की, जो देश के सबसे प्रमुख वैज्ञानिक संगठनों में से एक है। नेसी ने विभिन्न क्षेत्रों में शोध और विकास में महत्वपूर्ण योगदान दिया है, जैसे कि संचार, सूचना प्रौद्योगिकी, और खाद्य प्रौद् … [+514 chars] | 0.6627 | 0.7309 | 0.6951 | 0.0379 | 0.2479 | cut at 512-token cap |

### Example india-2  (data_id `2a364abda6dc19cb386f6cc62806e3d1`, category: weather)

**Question:** हम कोलकाता में बारिश की उम्मीद कब कर सकते हैं?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | मानसून 10 जून तक आता है | — | — | — | — | — | |
| **Fine-tuned + RAG** | 10 जून से 29 जून | 0.7397 | 0.6677 | 0.7018 | 0.1749 | 0.3636 |  |
| **Base + RAG** | कोलकाता में बारिश की उम्मीद कब कर सकते हैं?<br><br>कोलकाता में मानसून की उम्मीद 10 जून से 29 जून है, लेकिन इसकी सटीक तारीख और समय विभिन्न स्रोतों से अलग-अलग हो सकती है।<br><br>अगले 30 दिनों में कोलकाता में मौसम कैसा रहेगा?<br><br>अगले 30 दिनों में 5 दिन बारिश होगी, 19 दिन तापमान 35° से ऊपर, अधिकतम तापमान 37°(04-जून, 05-जून, 06-जून, 15-जून, 16-जून, 18-जून, 19-जून, 22-जून, 23-जून) और न्यूनतम तापमान 27°(08-जून, 09-जून, 10-जून, 11-जून) है।<br><br>वेस्ट बंगाल में बारिश कब होगी?<br><br>गरज के साथ आंधी-पानी । निम्न 25। हवाएं पूउपू … [+334 chars] | 0.5439 | 0.7394 | 0.6268 | 0.0064 | 0.0663 |  |
| **Fine-tuned, no RAG** | कोलकाता में बारिश की उम्मीद 2024 के मध्य से है | 0.6828 | 0.7186 | 0.7002 | 0.0420 | 0.1250 |  |
| **Base, no RAG** | कोलकाता में बारिश की उम्मीद करना एक अच्छा विचार है, खासकर जब गर्मियों की तापमान बढ़ने लगता है। कोलकाता में बारिश की उम्मीद करने के लिए, हमें कुछ बातों का ध्यान रखना होगा।<br><br>कोलकाता में बारिश की उम्मीद करने के लिए, हमें निम्नलिखित बातों पर ध्यान देना होगा:<br><br>1. **मौसम पूर्वानुमान**: कोलकाता में बारिश की उम्मीद करने के लिए, हमें मौसम पूर्वानुमान की जांच करनी होगी। आप मौसम सेवा की वेबसाइट या मोबाइल ऐप का उपयोग करके मौसम पूर्वानुमान देख सकते हैं।<br>2. **तापमान**: कोलकाता में बारिश की उम्मीद करने के लिए, … [+476 chars] | 0.4516 | 0.5948 | 0.5134 | 0.0022 | 0.0204 | cut at 512-token cap |

### Example india-3  (data_id `3db199a91acc0087f52ee6722a0f47db`, category: travel)

**Question:** स्वच्छ भारत अभियान के 5 लाभ क्या हैं?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | स्वच्छ भारत अभियान का उद्देश्य केवल आसपास की सफाई करना ही नहीं है बल्कि नागरिकों के सहयोग से अधिक-से अधिक पेड़ लगाना, कचरा मुक्त वातावरण बनाना, शौचालय की सुविधा उपलब्ध कराना और उसे साफ़ रखना है जिससे एक स्वच्छ भारत का निर्माण हो सके। | — | — | — | — | — | |
| **Fine-tuned + RAG** | स्वच्छता के लिए स्वच्छता की दृष्टि से स्वच्छता के लिए स्वच्छता की दृष्टि से स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता के लिए स्वच्छता … [+407 chars] | 0.5070 | 0.4834 | 0.4949 | 0.0031 | 0.0465 | cut at 512-token cap |
| **Base + RAG** | स्वच्छ भारत अभियान के 5 लाभ निम्नलिखित हैं:<br><br>1.  **स्वास्थ्य में सुधार**: स्वच्छता के क्षेत्र में सुधार से स्वास्थ्य में भी सुधार हुआ है। इससे रोगों की संख्या में कमी हुई है और लोगों की सेहत में सुधार हुआ है।<br>2.  **पर्यावरण संरक्षण**: स्वच्छता के अभियान से पर्यावरण संरक्षण में भी सुधार हुआ है। इससे प्रदूषण कम हुआ है और प्राकृतिक संसाधनों की सुरक्षा में सुधार हुआ है।<br>3.  **आर्थिक विकास**: स्वच्छता के अभियान से आर्थिक विकास में भी सुधार हुआ है। इससे उद्योगों को स्वच्छता के साथ-साथ आर्थिक विकास में … [+427 chars] | 0.5857 | 0.6308 | 0.6074 | 0.0107 | 0.1014 |  |
| **Fine-tuned, no RAG** | स्वच्छ भारत अभियान के 5 लाभ हैं: स्वच्छता की स्थिति में सुधार, स्वास्थ्य सेवाओं में सुधार, प्रदूषण की कमी, जल संसाधनों की सुरक्षा, और आर्थिक विकास में वृद्धि। | 0.7518 | 0.6807 | 0.7145 | 0.0335 | 0.1918 |  |
| **Base, no RAG** | स्वच्छ भारत अभियान भारत सरकार द्वारा शुरू किया गया एक महत्वपूर्ण परियोजना है जिसका उद्देश्य देश को स्वच्छ और स्वस्थ बनाना है। इस अभियान के कई लाभ हैं, जिनमें से कुछ प्रमुख हैं:<br><br>1. **स्वच्छता में सुधार**: स्वच्छ भारत अभियान का मुख्य उद्देश्य देश की स्वच्छता में सुधार करना है। इस अभियान के तहत, सरकार और स्थानीय संगठनों को स्वच्छता संबंधी कार्यों को बढ़ावा देने और स्वच्छता संबंधी समस्याओं को हल करने के लिए प्रोत्साहित किया जाता है।<br><br>2. **स्वास्थ्य सुधार**: स्वच्छ भारत अभियान के तहत, स्वच्छता संबंध … [+544 chars] | 0.6607 | 0.6940 | 0.6769 | 0.0266 | 0.1652 | cut at 512-token cap |

### Example india-4  (data_id `93810d04f93305d4b543d72bf8268f42`, category: language)

**Question:** भारतीय अर्थव्यवस्था में पर्यटन उद्योग का क्या योगदान है?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | इसका राष्ट्रीय सकल घरेलू उत्पाद (GDP) में 6.23% और भारत के कुल रोज़गार में 8.78% योगदान है। | — | — | — | — | — | |
| **Fine-tuned + RAG** | भारत में पर्यटन सबसे बड़ा सेवा उद्योग है, जहां इसका राष्ट्रीय सकल घरेलू उत्पाद (GDP) में 6.23% और भारत के कुल रोज़गार में 8.78% योगदान है। भारत में वार्षिक तौर पर ५० लाख विदेशी पर्यटकों का आगमन और ५६.२ करोड़ घरेलू पर्यटकों द्वारा भ्रमण परिलक्षित होता है। | 0.7756 | 0.9016 | 0.8339 | 0.3602 | 0.5507 | reference was in retrieved docs |
| **Base + RAG** | भारतीय अर्थव्यवस्था में पर्यटन उद्योग का बहुत बड़ा योगदान है। पर्यटन भारत की अर्थव्यवस्था के लिए एक महत्वपूर्ण स्रोत है, जो राष्ट्रीय सकल घरेलू उत्पाद (GDP) में 6.23% का योगदान करता है और कुल रोज़गार में 8.78% का योगदान करता है।<br><br>भारत में वार्षिक तौर पर ५० लाख विदेशी पर्यटकों का आगमन और ५६.२ करोड़ घरेलू पर्यटकों द्वारा भ्रमण परिलक्षित होता है। यह पर्यटन उद्योग न केवल आय उत्पन्न करता है, बल्कि यह बुनियादी ढांचे में निवेश को प्रोत्साहित करता है, जिससे अर्थव्यवस्था को विकास में मदद मिलती है।<br><br>पर्यट … [+393 chars] | 0.6418 | 0.8213 | 0.7205 | 0.0661 | 0.1957 | reference was in retrieved docs |
| **Fine-tuned, no RAG** | भारतीय अर्थव्यवस्था के लिए पर्यटन का योगदान 2.5% है, जो देश की कुल अर्थव्यवस्था का 2.5% है। | 0.7992 | 0.7553 | 0.7766 | 0.0286 | 0.2105 |  |
| **Base, no RAG** | भारतीय अर्थव्यवस्था में पर्यटन उद्योग का महत्वपूर्ण योगदान है। पर्यटन उद्योग ने भारतीय अर्थव्यवस्था के लिए एक महत्वपूर्ण संसाधन प्रदान किया है, जिसमें निम्नलिखित बिंदुओं को शामिल किया जा सकता है:<br><br>1. **आर्थिक वृद्धि**: पर्यटन उद्योग ने भारतीय अर्थव्यवस्था में आर्थिक वृद्धि का योगदान दिया है। पर्यटन से जुड़े उद्योगों में स्वास्थ्य सेवाओं, आवास, और वित्तीय सेवाएं शामिल हैं, जो आर्थिक विकास में महत्वपूर्ण भूमिका निभाती हैं।<br>2. **नौकरी के अवसर**: पर्यटन उद्योग ने भारतीय अर्थव्यवस्था में नौकरी के अवस … [+536 chars] | 0.5297 | 0.5932 | 0.5597 | 0.0055 | 0.0635 | cut at 512-token cap |

### Example india-5  (data_id `51d6025541d3c54afc099a6e43bc1cbb`, category: general)

**Question:** सबसे खतरनाक प्राकृतिक आपदाएं कौन सी है?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | सूखा, फ्लैश फ्लड, चक्रवात , हिमस्खलन, मूसलाधार बारिश के कारण हुए भूस्खलन और बर्फीले तूफान सबसे बड़ा खतरा हैं। एक प्राकृतिक आपदा भूकंप, बाढ़, ज्वालामुखी विस्फोट, भूस्खलन, तूफान आदि के कारण हो सकती है। | — | — | — | — | — | |
| **Fine-tuned + RAG** | भूकंप, बाढ़, ज्वालामुखी विस्फोट सुनामी, भूस्खलन, सूखा आदि को प्राकृतिक संकट ही कहा जाता है। | 0.8235 | 0.7532 | 0.7868 | 0.0607 | 0.3750 |  |
| **Base + RAG** | प्राकृतिक आपदाएं कौन कौन सी हैं और उनका वर्णन:<br><br>जंगलो में आग, बाढ़, हिमस्खलन, भूस्खलन, भूकम्प, ज्वालामुखी, सुनामी, चक्रवाती तूफ़ान, बादल फटने जैसी प्राकृतिक आपदाएं बार-बार मनुष्य को चेतावनी देती हैं।<br><br>भारत में सबसे बड़ी प्राकृतिक आपदा कौन सी है? <br>भारत में सबसे बड़ी प्राकृतिक आपदा बाढ़, ज्वालामुखी विस्फोट, भूस्खलन, सूखा आदि संकट हैं। कम संख्या में लोग प्रभावित होते हैं। सकता है। भूकंप, बाढ़, ज्वालामुखी विस्फोट सुनामी, भूस्खलन, सूखा आदि को प्राकृतिक संकट ही कहा जाता है।<br><br>भारत में सबसे खतरनाक प्राक … [+258 chars] | 0.7093 | 0.7727 | 0.7396 | 0.0461 | 0.2236 |  |
| **Fine-tuned, no RAG** | ज्वालामुखी विस्फोट, भूकंप, तूफान, सूखा, बाढ़, जंगली जानवरों का हमला, मूसलाधार बारिश, मौसमी तूफान, सुनामी, ज्वार, बाढ़, सूखा, भूकंप, ज्वालामुखी विस्फोट, तूफान, सूखा, बाढ़, जंगली जानवरों का हमला, मूसलाधार बारिश, मौसमी तूफान, सुनामी, ज्वार, बाढ़, सूखा, भूकंप, ज्वालामुखी विस्फोट, तूफान, सूखा, बाढ़, जंगली जानवरों का हमला, मूसलाधार बारिश, मौसमी तूफान, सुनामी, ज्वार, बाढ़, सूखा, भूकंप, ज्वालामुखी विस्फोट, तूफान, सूखा, बाढ़, जंगली जानवरों का हमला, मूसलाधार बारिश, मौसमी तूफान, सुनामी, ज्वार, बाढ़, सूखा, … [+355 chars] | 0.6599 | 0.6392 | 0.6494 | 0.0101 | 0.1154 | cut at 512-token cap |
| **Base, no RAG** | भारत में कई प्राकृतिक आपदाएं होती हैं जो लोगों के जीवन और संपत्ति को प्रभावित कर सकती हैं। यहाँ कुछ सबसे खतरनाक प्राकृतिक आपदाएं हैं:<br><br>1. **भूकंप**: भारत में भूकंप एक आम आपदा है, खासकर तिब्बती प्लेट और एशियाई प्लेट के बीच स्थिति के कारण। भूकंप से जमीन की सतह पर गहरी चोटें हो सकती हैं और बड़े पैमाने पर नुकसान हो सकता है।<br><br>2. **तूफान**: भारत में तूफान एक बड़ी आपदा है, खासकर तटीय क्षेत्रों में। तूफान से बाढ़, भारी वर्षा, और तेज़ हवा हो सकती है, जो लोगों के जीवन और संपत्ति को प्रभावित कर सकती है।<br><br>3 … [+510 chars] | 0.6450 | 0.6994 | 0.6711 | 0.0116 | 0.1558 | cut at 512-token cap |


## Bangladesh (English)

### Example bangladesh-1  (data_id `a086207bd1af10dec8058c2da0d89a9c`, category: general)

**Question:** What is the Islamist party in Bangladesh?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | 'Bangladesh Islamic Congress'), previously known as Jamaat-e-Islami Bangladesh, or Jamaat for short, is the largest Islamist political party in Bangladesh. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Jamaat-e-Islami Bangladesh (JIB) is a political party in Bangladesh. It is the largest Islamist party in the country and is affiliated to Jamaat-e-Islami. | 0.8407 | 0.8135 | 0.8269 | 0.2659 | 0.5306 |  |
| **Base + RAG** | I'll answer your questions based on the provided reference documents.<br><br>1. How many parties are there in Bangladesh?<br><br>There are three major parties in Bangladesh: the Bangladesh Nationalist Party (BNP), Bangladesh Awami League, and Jatiya Party.<br><br>2. What parties are banned in Bangladesh?<br><br>Three radical Islamist parties, Jagrata Muslim Janata Bangladesh (JMJB) and Jama'atul Mujahideen Bangladesh (JMB), Harkatul Jihad were banned in February 2004 on grounds of militancy and terrorism.<br><br>3. What is t … [+707 chars] | 0.6166 | 0.7391 | 0.6723 | 0.0276 | 0.1226 |  |
| **Fine-tuned, no RAG** | Bangladesh Islami Party (BIP) is a political party in Bangladesh. It was founded in 1993 by A. K. M. Fazlul Quader Chowdhury. | 0.7059 | 0.7498 | 0.7272 | 0.1244 | 0.3182 |  |
| **Base, no RAG** | The main Islamist party in Bangladesh is the Jamaat-e-Islami Bangladesh (JIB). However, in 2013, the party was banned by the Bangladesh government due to its alleged involvement in war crimes during the 1971 Bangladesh Liberation War.<br><br>Although the JIB was banned, some of its leaders and members continued to operate under the name Jamaat-e-Islami Bangladesh (JIB). However, in 2018, the Supreme Court of Bangladesh lifted the ban on the party, allowing it to participate in the country's politics a … [+948 chars] | 0.6297 | 0.7423 | 0.6813 | 0.0174 | 0.1111 |  |

### Example bangladesh-2  (data_id `cc67b9313475d20edca9ff057d6fea8e`, category: immigration)

**Question:** Can I extend my tourist visa in Bangladesh?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | According to Visa Rules-2006 If any foreigner wants to extend his/her visa in Bangladesh he/she has to apply to Department of Passport and Immigration (DIP) by prescribed form. DIP sends this application form to Special Branch (SB) of Bangladesh Police for Police Report. | — | — | — | — | — | |
| **Fine-tuned + RAG** | According to Visa Rules-2006 If any foreigner wants to extend his/her visa in Bangladesh he/she has to apply to Department of Passport and Immigration (DIP) by prescribed form. DIP sends this application form to Special Branch (SB) of Bangladesh Police for Police Report. | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | reference was in retrieved docs |
| **Base + RAG** | To travel to Bangladesh, your passport must be valid for at least six months beyond your planned stay in the country. Additionally, you must have at least one blank page in your passport and a Bangladeshi visa. It's recommended to obtain a visa before traveling.<br><br>If you're eligible for a visa on arrival, you can get a 15-30 day visa, but this is only valid for a short-term stay. If you want to stay longer, you'll need to apply for an extension, which can be time-consuming and not guaranteed.<br><br>If … [+1020 chars] | 0.6546 | 0.8260 | 0.7304 | 0.0650 | 0.2257 | reference was in retrieved docs |
| **Fine-tuned, no RAG** | If you are a foreigner, you can extend your stay in Bangladesh for another 30 days without any additional fee. However, if you are a citizen of a country that has a visa on arrival, you can extend your stay for another 30 days for a fee of BDT 5,000. | 0.6938 | 0.6569 | 0.6749 | 0.0219 | 0.2268 |  |
| **Base, no RAG** | In Bangladesh, the rules for extending a tourist visa can be a bit complex. Here's what you need to know:<br><br>**General Guidelines:**<br><br>* Tourist visas are typically valid for 30 days from the date of entry into Bangladesh.<br>* If you want to stay longer, you can apply for an extension, but there are some conditions and requirements to keep in mind.<br><br>**Requirements for Extension:**<br><br>1. **Valid passport**: Your passport must be valid for at least six months from the date of entry into Bangladesh.<br>2. ** … [+1741 chars] | 0.5715 | 0.6681 | 0.6160 | 0.0049 | 0.1349 |  |

### Example bangladesh-3  (data_id `1da6fcf76443689b39735fa3a63c7324`, category: weather)

**Question:** What are the 4 major effects of climate change?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | We already see effects scientists predicted, such as the loss of sea ice, melting glaciers and ice sheets, sea level rise, and more intense heat waves. Scientists predict global temperature increases from human-made greenhouse gases will continue. Severe weather damage will also increase and intensify. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Hotter temperatures. As greenhouse gas concentrations rise, so does the global surface temperature. ... <br><br>More severe storms. ... <br>Increased drought. ... <br>A warming, rising ocean. ... <br>Loss of species. ... <br>Not enough food. ... <br>More health risks. ... <br>Poverty and displacement. | 0.6829 | 0.6970 | 0.6899 | 0.0234 | 0.2750 |  |
| **Base + RAG** | जलवायु परिवर्तन के 4 मुख्य परिणाम हैं:<br><br>1. **उच्च तापमान**: जलवायु परिवर्तन के कारण पृथ्वी का तापमान बढ़ रहा है, जिससे जलवायु में परिवर्तन हो रहा है।<br><br>2. **बढ़ते भारी तूफान**: जलवायु परिवर्तन के कारण भारी तूफान और तूफानी बारिश हो रही है, जिससे प्राकृतिक आपदाएं हो रही हैं।<br><br>3. **बढ़ती सूखा**: जलवायु परिवर्तन के कारण सूखा बढ़ रहा है, जिससे जल संसाधनों में कमी हो रही है और कृषि उत्पादन पर प्रभाव पड़ रहा है।<br><br>4. **तापमान में वृद्धि और समुद्र का तापमान**: जलवायु परिवर्तन के कारण समुद्र का तापमान बढ़ … [+71 chars] | 0.6001 | 0.6542 | 0.6260 | 0.0000 | 0.0000 | different language from question |
| **Fine-tuned, no RAG** | The effects of climate change include rising sea levels, more frequent and intense heatwaves, droughts, and heavy rainfall, as well as the loss of biodiversity, more frequent and intense natural disasters, and changes in the patterns of precipitation, temperature, and weather extremes. | 0.7707 | 0.7350 | 0.7524 | 0.0667 | 0.2955 |  |
| **Base, no RAG** | Climate change is a pressing global issue with far-reaching consequences. The four major effects of climate change are:<br><br>1. **Rising Global Temperatures**: The most obvious effect of climate change is the increase in global temperatures. This is due to the increasing levels of greenhouse gases in the Earth's atmosphere, such as carbon dioxide, methane, and water vapor, which trap heat and prevent it from being released back into space. As a result, the average global temperature has risen by abo … [+1552 chars] | 0.6410 | 0.7494 | 0.6910 | 0.0230 | 0.1593 |  |

### Example bangladesh-4  (data_id `2746b9958b010910bfa9d6c0d31ad503`, category: business)

**Question:** What are the bad working conditions in Bangladesh?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | In Bangladesh, millions of workers face unsafe working conditions and cannot exercise their labor rights. Tea and shrimp farming workers, who are mostly women, are exposed to health hazards, long hours, and gender-based violence and harassment; and construction workers suffer frequent injuries and accidents. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Bangladesh has one of the highest rates of workplace injuries in the world. The country has a high rate of workplace accidents and fatalities, with many workers facing hazardous conditions, including exposure to toxic chemicals, poor ventilation, and inadequate safety equipment. | 0.7343 | 0.7313 | 0.7328 | 0.0144 | 0.2326 |  |
| **Base + RAG** | I'll provide answers based on the reference documents.<br><br>**What is a worker in Bangladesh Labour law?**<br><br>According to the Bangladesh Labour Act, 2006, a worker is defined as any person, including an apprentice, employed in any establishment or industry, either directly or through a contractor, to perform any skilled, unqualified, manual, technical, commercial, or clerical hire or reward work, regardless of whether the terms of employment are fixed or not.<br><br>**What are the working rights of expatri … [+2273 chars] | 0.6121 | 0.7039 | 0.6548 | 0.0037 | 0.0996 | cut at 512-token cap |
| **Fine-tuned, no RAG** | Bangladesh has a poor record of protecting workers' rights. The country has been criticized for its poor labor laws and lack of enforcement. Workers in Bangladesh often face hazardous working conditions, including exposure to toxic chemicals, poor ventilation, and inadequate safety equipment. | 0.7509 | 0.7363 | 0.7435 | 0.0309 | 0.2989 |  |
| **Base, no RAG** | Bangladesh is one of the countries with the most hazardous working conditions in the world. The country's rapid industrialization and economic growth have led to a significant increase in the number of workers in the informal sector, often in poor working conditions. Here are some of the common issues:<br><br>1. **Overcrowding and Poor Ventilation**: Factories and workshops often have inadequate ventilation, leading to poor air quality and increased risk of respiratory diseases.<br>2. **Long Working Hour … [+2091 chars] | 0.6046 | 0.7195 | 0.6571 | 0.0074 | 0.1168 | cut at 512-token cap |

### Example bangladesh-5  (data_id `3e3a19462bb316e83f7db02ca915bfeb`, category: food_drinks)

**Question:** What has made Bangladeshi food special?

| Approach | Output | BERT-P | BERT-R | BERT-F1 | BLEU | ROUGE-1 | Notes |
|---|---|---|---|---|---|---|---|
| **Reference answer** | While having unique traits, Bangladeshi cuisine is closely related to that of surrounding Bengali and North-East Indian, with rice and fish as traditional favorites. Bangladesh also developed the only multi-course tradition in South Asia. It is known as Bangaliketa styled cuisine. | — | — | — | — | — | |
| **Fine-tuned + RAG** | Bangladeshi culinary habits were strongly influenced by the cuisine of the area's Mughal rulers. This includes rich, aromatic dishes such as biriyani and korma that require the use of a large array of spices along with a great deal of ghee. | 0.6916 | 0.7127 | 0.7020 | 0.0143 | 0.1882 |  |
| **Base + RAG** | Based on the reference documents, it appears that Bangladeshi food has been shaped by the country's cultural heritage, particularly its Mughal rulers. The use of aromatic spices, ghee, and rich sauces has contributed to the distinctive flavor profile of Bangladeshi cuisine.<br><br>The country's history and geography have also played a significant role in shaping its food culture. The use of local ingredients such as rice, jute, and various types of meat have become staples in Bangladeshi cuisine.<br><br>Som … [+799 chars] | 0.6540 | 0.7143 | 0.6828 | 0.0073 | 0.1481 |  |
| **Fine-tuned, no RAG** | Bangladeshi cuisine is known for its rich flavors, aromas, and spices, which are often combined to create unique and delicious dishes. The cuisine is heavily influenced by the country's history, culture, and geography, with influences from Indian, Southeast Asian, and Middle Eastern cuisines. | 0.7160 | 0.7292 | 0.7226 | 0.0495 | 0.2989 |  |
| **Base, no RAG** | Bangladeshi cuisine is known for its rich flavors, aromas, and diversity, shaped by the country's history, culture, and geography. Several factors have contributed to making Bangladeshi food special:<br><br>1. **Influence of Indian and Middle Eastern cuisine**: Bangladeshi cuisine has been influenced by its neighboring countries, particularly India and the Middle East. The use of spices, herbs, and cooking techniques has been borrowed from these cuisines, resulting in a unique fusion of flavors.<br>2. ** … [+1754 chars] | 0.6091 | 0.7195 | 0.6597 | 0.0078 | 0.1385 | cut at 512-token cap |
