# Synthetic data spot-check — cycle 1

20–30 sampled pairs for the user's human check **before any
training consumes them**. Mark any wrong pair — a bad synthetic
pair teaches a bad translation. Nothing here has been trained on.

| # | Set | Direction | Source | Target |
|---|-----|-----------|--------|--------|
| 1 | codemix | eng_Latn → tel_Telu | Task complete ho gaya hai. | పని పూర్తయింది. |
| 2 | codemix | eng_Latn → tel_Telu | Please email Kavya about this kal. | దయచేసి దీని గురించి Kavya కి రేపు ఈమెయిల్ చేయండి. |
| 3 | codemix | eng_Latn → hin_Deva | Amit se call par baat karni hai. | Amit से कॉल पर बात करनी है। |
| 4 | greetings | tel_Telu → eng_Latn | దయచేసి నివేదిక పంపండి. | Please send the report. |
| 5 | greetings | hin_Deva → tel_Telu | स्वागत है। | స్వాగతం. |
| 6 | codemix | eng_Latn → tel_Telu | Rahul ko update de dijiye. | Rahul కి అప్‌డేట్ ఇవ్వండి. |
| 7 | codemix | tel_Telu → eng_Latn | Training పది గంటల నుంచి మొదలవుతుంది. | The training starts from ten o'clock. |
| 8 | codemix | eng_Latn → hin_Deva | The meeting is on Friday na? | बैठक शुक्रवार को है ना? |
| 9 | greetings | guj_Gujr → hin_Deva | બધું સારું છે. | सब कुछ ठीक है। |
| 10 | greetings | tel_Telu → hin_Deva | మీరు నన్ను వినగలరా? | क्या आप मुझे सुन सकते हैं? |
| 11 | greetings | tel_Telu → hin_Deva | దయచేసి సమయానికి చేరండి. | कृपया समय पर जुड़िए। |
| 12 | greetings | hin_Deva → guj_Gujr | कृपया समय पर जुड़िए। | કૃપા કરીને સમયસર જોડાઓ. |
| 13 | codemix | eng_Latn → hin_Deva | The report is due on Thursday, please jaldi karo. | रिपोर्ट गुरुवार तक देनी है, कृपया जल्दी कीजिए। |
| 14 | codemix | eng_Latn → hin_Deva | Please document share kar dijiye. | कृपया दस्तावेज़ साझा कीजिए। |
| 15 | codemix | eng_Latn → tel_Telu | Rahul ko email bhej dijiye. | Rahul కి ఈమెయిల్ పంపండి. |
| 16 | greetings | eng_Latn → guj_Gujr | The meeting starts tomorrow morning. | મીટિંગ આવતીકાલે સવારે શરૂ થશે. |
| 17 | codemix | eng_Latn → guj_Gujr | Sneha ko report bhej dijiye. | Sneha ને રિપોર્ટ મોકલી દો. |
| 18 | codemix | eng_Latn → guj_Gujr | Amit ko update de dijiye. | Amit ને અપડેટ આપી દો. |
| 19 | codemix | tel_Telu → eng_Latn | Meeting ఐదు గంటలకు ఉంది, please join అవ్వండి. | The meeting is at five o'clock, please join. |
| 20 | greetings | eng_Latn → guj_Gujr | Have a good weekend. | તમારો સપ્તાહાંત સારો રહે. |
| 21 | greetings | tel_Telu → hin_Deva | శుభోదయం, మీరు ఎలా ఉన్నారు? | शुभ प्रभात, आप कैसे हैं? |
| 22 | greetings | guj_Gujr → hin_Deva | સુપ્રભાત. | शुभ प्रभात। |
| 23 | codemix | eng_Latn → guj_Gujr | Deadline kal hai. | ડેડલાઇન કાલે છે. |
| 24 | codemix | eng_Latn → tel_Telu | Please tell Arjun the meeting is kal. | Arjun కి సమావేశం రేపు అని చెప్పండి. |

Sampled from 720 greeting pairs and 1070 code-mixed pairs (seed 13).
Full files: `training/data/synthetic_greetings.jsonl`, `training/data/synthetic_codemix.jsonl`.
