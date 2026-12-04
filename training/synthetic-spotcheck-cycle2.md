# Synthetic data spot-check — cycle 2

20–30 sampled pairs for the user's human check **before any
training consumes them**. Mark any wrong pair — a bad synthetic
pair teaches a bad translation. Nothing here has been trained on.

Cycle-2 changes vs cycle 1: targeted share cut 19.99% → 10.50%; general Telugu raised (extra 1,152 rows); new gu→en how/why contrast bank (160 how + 40 why) targeting the cycle-1 probe failure.

| # | Set | Direction | Source | Target |
|---|-----|-----------|--------|--------|
| 1 | greetings | tel_Telu → guj_Gujr | సమావేశానికి స్వాగతం. | મીટિંગમાં તમારું સ્વાગત છે. |
| 2 | how-gu-en | guj_Gujr → eng_Latn | તમે શા માટે મોડા છો? | Why are you late? |
| 3 | extra-te (samanantar) | eng_Latn → tel_Telu | He promised to convert RTC employees into government employees. | ఆర్‌టిసి ఉద్యోగులను ప్రభుత్వ ఉద్యోగులుగా పరిగణించేందుకు అంగీకారం తెలిపింది. |
| 4 | greetings | guj_Gujr → hin_Deva | તે સાચું છે. | यह सही है। |
| 5 | greetings | hin_Deva → eng_Latn | नमस्ते, सब कैसा है? | Hello, how is everything? |
| 6 | codemix | eng_Latn → guj_Gujr | Schedule change ho gaya hai. | શેડ્યૂલ બદલાઈ ગયું છે. |
| 7 | codemix | eng_Latn → hin_Deva | Mujhe leave chahiye Friday ko. | मुझे शुक्रवार को छुट्टी चाहिए। |
| 8 | how-gu-en | guj_Gujr → eng_Latn | તમે મુંબઈ કેવી રીતે જશો? | How will you go to Mumbai? |
| 9 | greetings | eng_Latn → hin_Deva | Could you repeat that, please? | क्या आप इसे दोहरा सकते हैं? |
| 10 | codemix | guj_Gujr → eng_Latn | શું હું દાવા file કરું? | Can I lodge a complaint? |
| 11 | how-gu-en | guj_Gujr → eng_Latn | તમારી કાર કેવી છે? | How is your car? |
| 12 | codemix | eng_Latn → guj_Gujr | The training is at eleven o'clock. | તાલીમ અગિયાર વાગ્યે છે. |
| 13 | how-gu-en | guj_Gujr → eng_Latn | તમે કેવી રીતે મદદ કરી શકો? | How can you help? |
| 14 | greetings | tel_Telu → guj_Gujr | అంతా బాగుంది. | બધું સારું છે. |
| 15 | extra-te (samanantar) | eng_Latn → tel_Telu | The study revealed several interesting facts. | ఈ సర్వేలో యువతులు పలు ఆసక్తికర అంశాలు వెల్లడించారు. |
| 16 | extra-te (samanantar) | eng_Latn → tel_Telu | A city development plan has already been prepared. | పట్టణ ప్రగతికి సంబంధించిన విధివిధానాలు ఇప్పటికే రూపొందించారు. |
| 17 | how-gu-en | guj_Gujr → eng_Latn | તમે કેમ છો, રાહુલ? | How are you, Rahul? |
| 18 | extra-te (flores-dev) | tel_Telu → hin_Deva | "Ethiopia మరియు Kenyaలో ""ప్రముఖ స్థలాలను"" పేల్చివేయడానికి ఆత్మహుతి దళాల వాడకాన్ని ప్రతేకంగా పేర్కొన్నట్లు ఒక తెలియని సోర్స్ నుండి సమాచారం అందుకున్నట్లు U.S. తెలిపింది." | अमेरिका का कहना है कि उसे एक अज्ञात स्रोत से जानकारी मिली है जो विशेष रूप से कहता है कि आत्मघाती हमलावरों के उपयोग से इथियोपिया और केन्या में “प्रमुख स्थलों” को उड़ा दिया जायेगा। |
| 19 | how-gu-en | guj_Gujr → eng_Latn | તમારો સપ્તાહાંત કેવો રહ્યો? | How was your weekend? |
| 20 | how-gu-en | guj_Gujr → eng_Latn | તમે શા માટે રજા લીધી? | Why did you take leave? |
| 21 | extra-te (flores-dev) | hin_Deva → tel_Telu | करीब 3000 साल बाद, 1610 में इटली के खगोलविद गैलिलियो गैलीलेई ने एक दूरबीन का इस्तेमाल करते हुए यह देखा कि शुक्र के चरण हैं, ठीक वैसे ही जैसे चंद्रमा के हैं। | దాదాపు మూడు వేల సంవత్సరాల తరువాత, 1610లో, ఇటలీ ఖగోళ శాస్త్రవేత్త గెలీలియో గెలీలీ చంద్రుని లాగా శుక్రుడికి ఉన్న  దశలను  గమనించడానికి ఒక టెలిస్కోప్ ను ఉపయోగించారు. |
| 22 | how-gu-en | guj_Gujr → eng_Latn | તમે રિપોર્ટ કેવી રીતે બનાવો છો? | How do you make the report? |
| 23 | extra-te (flores-dev) | hin_Deva → tel_Telu | यह पहली बार है जब बल्क ई-मेल और स्पैम को, अनचाहे डिस्ट्रिब्यूटर से उपयोगकर्ता के मेलबॉक्स में आने से रोकने के लिए, 2003 में बनाए गए कानून का इस्तेमाल करके विश्वास हासिल किया गया. | అనధికార  పంపిణీ నుండి  వినియోగదారుల మెయిల్‌బాక్స్‌ల లోకి  బల్క్ ఇమెయిల్‌ అంటే  స్పామ్ నిరోధించడానికి  2003లో అమలు చేసిన చట్టాన్ని ఉపయోగించి ఆరోపణ చేయడం  ఇదే మొదటిసారి. |
| 24 | codemix | eng_Latn → guj_Gujr | Kavya ko update de dijiye. | Kavya ને અપડેટ આપી દો. |

Sampled from 200 how/why pairs, 1152 extra Telugu general rows, 440 code-mixed pairs in the mix and 240 greeting pairs in the mix (seed 23).
Full files: `training/data/synthetic_how_gu_en.jsonl`, `training/data/extra_general_te.jsonl`, `training/data/synthetic_codemix.jsonl`, `training/data/synthetic_greetings.jsonl`.
Mix: `training/data/mix-cycle2-topup.jsonl` (8378 rows, targeted share 10.50%).
