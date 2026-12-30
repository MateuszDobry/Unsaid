# Voice personalization · Team handoff

The module turns a confirmed phrase into a WAV using a short reference clip. A person anticipating voice loss can record a sample beforehand. Someone with an existing recording can use it if the clip contains clear speech. Without a usable sample, this version cannot recreate the voice.

## Design choices

- [Qwen3-TTS 12Hz 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) supports multilingual voice cloning. FFmpeg prepares 24 kHz mono audio. Speaker-only conditioning avoids asking for a transcript or training a new model per person.
- [OPUS-MT English to Chinese](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/discussions/26) translates on demand using a pinned safetensors checkpoint. The language selector controls speech synthesis. Only English to Chinese has automatic translation.
- The process keeps one voice profile and up to 12 generated clips. Enrolling another voice resets the clip cache. Translation caching is independent of the speaker.

## Local HTTP contract

Use the same origin at `http://127.0.0.1:8000`. A separate frontend needs a same-origin integration or a backend relay. The service checks Host and Origin and has no authentication.

| POST route | Body | Success |
| --- | --- | --- |
| /voice/create | Raw audio bytes, application/octet-stream | Ready |
| /translate | `{"text":"I need some water."}` | JSON with a translation field |
| /voice/synthesize | `{"text":"我需要一些水。","language":"Chinese"}` | audio/wav |

Enroll before synthesis. Supported language values are English, Chinese and Russian. Text length is 1–280 characters. Display error responses instead of playing an earlier clip. Never automatically speak an unconfirmed prediction.

## Validation and next steps

The author reported a working local Mac demo with v3. GPU latency and speaker similarity remain unmeasured. The current server processes requests serially and returns a complete WAV. It does not stream.

For a latency test, warm up once, then time ten distinct short phrases per language using the X-Seconds response header. Record translation and synthesis separately. Measure click-to-playback on the client as well. Report repeated phrases separately because they can hit the cache. Prioritize streaming if waiting for the full clip slows conversation.
