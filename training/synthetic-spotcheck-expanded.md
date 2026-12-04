# Spot-check: expanded greetings (Groq paraphrase run)

24 sampled pairs from `training/data/synthetic_greetings_expanded.jsonl` (2,578 kept, 68 dropped on anchor/format checks).
Same rule as cycle 1: say which ones are OK. Nothing here trains until you approve.

1. [tel_Telu->guj_Gujr] క్షమించండి, మీరు నా కోసం నెమ్మదిగా మాట్లాడగలరా?  =>  માફ કરશો, શું તમે મારા માટે ધીમા બોલી શકો છો?
2. [tel_Telu->eng_Latn] శుభోదయం, మీ వారాంతం ఎలా ఉంది?  =>  Good morning, how was your weekend?
3. [guj_Gujr->tel_Telu] સાવધાન રહો, શ્રીમતી પટેલ—શુભ રાત્રી.  =>  జాగ్రత్తగా ఉండండి, శ్రీమతి Patel—శుభ రాత్రి.
4. [hin_Deva->guj_Gujr] अच्छी नींद लो, एलेक्स।  =>  સારો ઊંઘો, એલેક્સ.
5. [tel_Telu->guj_Gujr] హలో, మీరు ఎలా ఉన్నారు?  =>  હેલો, તમે કેમ છો?
6. [eng_Latn->hin_Deva] Our team huddle begins at ten o'clock.  =>  हमारी टीम की बैठक दस बजे शुरू होती है।
7. [eng_Latn->tel_Telu] Hello Sam, how are you doing this evening?  =>  హలో సామ్, మీరు ఈ సాయంత్రం ఎలా ఉన్నారు?
8. [guj_Gujr->tel_Telu] આગલા અઠવાડિયે કોન્ફરન્સમાં  =>  తదుపరి వారం కాన్ఫరెన్సులో కలుసుకుందాం, అలెక్స్.
9. [eng_Latn->tel_Telu] I can’t follow this, Michael, as we discuss it in today’s briefing.  =>  నేను దీనిని అనుసరించలేను, మైఖేలు, ఎందుకంటే మనం దీనిని ఈరోజు బ్రీఫింగ్‌లో చర్చిస్తున్నాం.
10. [guj_Gujr->eng_Latn] આરામથી રહો, મિત્રો.  =>  Rest easy, folks.
11. [hin_Deva->tel_Telu] मैं आज बाद में आपको कॉल करके वापस संपर्क करूँगा, कार्लोस।  =>  నేను ఈ రోజు తర్వాత మీకు కాల్ ద్వారా తిరిగి సంప్రదిస్తాను, కార్లోస్.
12. [hin_Deva->tel_Telu] मैं इस दोपहर तुम्हारे समर्थन के लिए, प्रिया, बहुत आभारी हूँ।  =>  ప్రియా, ఈ మధ్యాహ్నం మీ సహాయానికి నేను ఎంతో కృతజ్ఞుడిని.
13. [guj_Gujr->eng_Latn] નમસ્તે, આ બપોરે.  =>  Greetings this afternoon.
14. [hin_Deva->tel_Telu] शाम, कार्लोस—आप कैसे रहे हैं?  =>  సాయంత్రం, కార్లోస్—మీరు ఎలా ఉన్నారు?
15. [eng_Latn->guj_Gujr] I’m doing fine, thanks.  =>  હું સારું છું, આભાર.
16. [guj_Gujr->hin_Deva] અરે, તારી મા કેવી છે?  =>  अरे, तुम्हारी माँ कैसी हैं?
17. [guj_Gujr->hin_Deva] હાય, તમે આજે કેવી રીતે અનુભવી રહ્યા છો?  =>  हाय, आप आज कैसे महसूस कर रहे हैं?
18. [eng_Latn->guj_Gujr] Thank you very much, thanks a lot for the quick response.  =>  ખૂબ ખૂબ આભાર, ઝડપી પ્રતિસાદ માટે ઘણો આભાર.
19. [guj_Gujr->tel_Telu] હેલો, પ્રિયા, હાલ બધું કેવી રીતે ચાલી રહ્યું છે?  =>  హలో, ప్రియా, ఇప్పుడెంతా ఎలా జరుగుతోంది?
20. [hin_Deva->eng_Latn] जॉन की ब्रीफ़िंग कल सुबह शुरू होगी।  =>  John's briefing begins tomorrow morning.
21. [eng_Latn->hin_Deva] How are the little ones with you?  =>  आपके साथ छोटे बच्चे कैसे हैं?
22. [eng_Latn->guj_Gujr] Sweet dreams, team.  =>  મીઠા સપના, ટીમ.
23. [eng_Latn->guj_Gujr] Could you, Sarah, send over the report before the evening meeting?  =>  સારા, શું તમે સાંજની બેઠક પહેલાં રિપોર્ટ મોકલી શકો છો?
24. [hin_Deva->tel_Telu] सुप्रभात, जेमी—काम कैसे चल रहा है?  =>  శుభోదయం, జేమీ—పని ఎలా సాగుతోంది?
