# Unsaid (未说出口)

**In one sentence:** Unsaid reads your silent lips and says the sentence out loud for you, in your own language or another one, in your own voice.

**In about 50 words:** Some people cannot speak but can still move their lips. Unsaid turns a short silent video into speech. Mouth a sentence in English, and the person next to you hears it in Chinese, in your own voice. If the app is not sure, it does not guess. It shows three options.

---

## The problem and the theme

Imagine waking up after throat surgery. You cannot speak. You went abroad to see a specialist, and you do not know the language.

After throat surgery or with a breathing tube, many people can still move their lips, but nobody hears them. Others can only whisper, and feel uncomfortable doing it. The theme is 未竟之事, unfinished business. For us, the most painful unfinished business is what we never managed to say.

## Our story

The grandfather of our team leader's best friend had his larynx removed a few years ago. Our team leader talked with him and asked what was hardest and what would help people like him most.

- He was stressed and afraid that he could no longer speak and that nobody would understand him.
- He knew he would miss his own voice.
- Right after surgery, he struggled to tell nurses and family what he needed. He was not used to technology, and typing on a phone took him a long time.
- He did not want to use devices that make a voice sound mechanical.
- With time he came to accept it, but he still missed a faster way to talk. His family missed hearing his voice.

We also heard about a deaf person, a friend of a friend, who does not speak. Abroad, they would like to translate as quickly as people who talk into a microphone, instead of typing every message.

We built Unsaid for these needs: no typing, your own voice, and another language when you need it.

## Four questions

- **What:** help people who have no voice say their own words again.
- **Why:** typing is slow, and electronic voice devices do not sound like you. It is also hard to say your own words in another language.
- **How:** read the lips, let the person choose when the app is not sure, then speak in their voice and in the chosen language.
- **Now:** it works as a web page on a phone and a laptop. Move your lips in English, and people hear Chinese.

## What it does

You show an open palm, mouth a sentence without sound, and show your palm again. The app shows the text and speaks it.

## How it works

1. The camera records a short silent video. The microphone is not used.
2. A lip-reading model finds the sentence that best matches your lips.
3. If it is not sure, it also checks similar everyday sentences and ideas from a language model, then shows three options.
4. The chosen sentence is translated and spoken in your voice, made from one short recording.

## What is new

Unsaid brings three things together in one simple web page: silent lips in one language, speech in another language, and your own voice.

**AI should never put words in your mouth.** When Unsaid is not sure, it says nothing. It shows three options, and you choose or cancel.

## Results

We tested 35 silent phone clips of 4 teammates (30 English, 5 Russian), without training on their faces. Unsaid spoke 28 at once, all correct. The other 7 times it did not guess. It asked the person to choose. When sure, it typically needs about 1.5 seconds.

## Open projects, models and tools we used

- **English lip reading:** FLARE, fairseq
- **Russian and Polish lip reading:** MultiVSR, VTP
- **Chinese lip reading:** CNVSRC 2025 baseline
- **Mouth cropping, face and palm detection:** USR 2 preprocessing, MediaPipe
- **Suggestions and translation:** Qwen3.5-4B, Qwen2.5-1.5B; OPUS-MT as a backup
- **Voice:** Qwen3-TTS; Chatterbox Multilingual for Polish
- **Everyday sentences:** Tatoeba (CC BY 2.0 FR)
- **AI coding tool:** Claude Code

**What we made during the event:** the web app, the server that connects the models, the sentence list and search, the three-option step, palm control, and the link between lip reading, translation and personal voice. The models above are public and pre-trained. We did not train them.

## Next steps

Test with patients and doctors, support more free sentences, and work without the internet.

**Team:** LockedInBober
