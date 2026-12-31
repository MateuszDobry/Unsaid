# Unsaid voice studio

**LockedInBober · Voice personalization prototype**

Unsaid aims to help people who can still mouth words after laryngeal surgery take part in conversations. The proposed app reads lip movements, suggests phrases and lets the speaker choose what to say.

This repository includes a runnable **voice studio**. Start with typed or confirmed text and a recording of your own voice. Generate a new sentence in English, Mandarin or Russian. For English to Mandarin, you can review the translation before generating audio. Camera input and phrase ranking are still separate research work.

- [Team summary and integration contract](SUMMARY.md)
- [Voice application](unsaid_qwen_v3.py)
- [User research and visual speech recognition](../reaserch/README.md)

## Run locally

Use Python 3.11 and install FFmpeg and SoX. On macOS with Homebrew run `brew install ffmpeg sox`. On Ubuntu run `sudo apt-get install ffmpeg sox`.

From the repository root:

```bash
cd voice
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python unsaid_qwen_v3.py
```

Open [Voice Studio](http://127.0.0.1:8000/) on the same machine. Leave the terminal running. Initial model downloads require access to Hugging Face. The app selects CUDA when available and otherwise uses CPU, including on Mac. For a GPU deployment install a compatible CUDA build of PyTorch first.

## Try a conversation

1. Choose a clean 10–15 second recording of your own voice and click **Use my recording**. The file must contain at least six seconds and fit within 15 MB. Only the first 20 seconds are processed.
2. Enter a different sentence, for example “Could you open the window?” Choose English, click **Generate speech** and press play.
3. Click **Translate English to Chinese**. Review the Mandarin text, then generate again. To bypass translation, paste Chinese text and select Mandarin.
4. Save the WAV if needed. Stop the process with Ctrl+C to clear the in-memory profile.

To diagnose translation separately, run `python unsaid_qwen_v3.py --test-translation`. If translation fails, check model download access. For audio conversion failures check `ffmpeg -version`.

## Privacy and limitations

Use only recordings you have permission to use. Keep this single-user demo on localhost. Anyone with access to the server can replace or use the active profile. A remote deployment processes voice data on that machine. Generated speech may sound different from the speaker. Always confirm the wording and translation before playback.
