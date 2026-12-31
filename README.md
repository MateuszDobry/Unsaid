# Unsaid (未说出口)

**LockedInBober · hackathon prototype**

Unsaid reads silent lip movements and says the sentence out loud, in the same language or another one, in the speaker's own voice. It is made for people who can move their lips but cannot speak.

> Research prototype. It is not a medical device and must not be used for emergencies or medical decisions.

## How it works

1. The browser records a short silent video. Start and stop with an open palm, a key or a button.
2. A lip-reading model scores a list of everyday sentences against the lips. Different ways to say the same thing count as one meaning.
3. If the match is clear, the app speaks at once.
4. If not, it reads the lips freely, compares similar everyday sentences and ideas from a language model, and shows exactly three options. The person chooses.
5. The sentence is translated and spoken in the person's voice.

An optional field, "What were you asked?", helps the app suggest better options.

## Languages

| | Lips | Voice |
|---|---|---|
| English | yes, strongest | yes |
| Chinese | yes | yes |
| Russian | yes | yes |
| Polish | yes | yes, separate model |

## Results

35 silent phone clips of 4 teammates (30 English, 5 Russian), sentences from our list, no training on their faces:

| | Clips |
|---|---|
| Spoken at once | 28 |
| of these, wrong | 0 |
| Asked with three options | 7 |

When the app was sure, the median answer time was about 1.5 seconds.

## Parts

| Part | Port | Job |
|---|---|---|
| `serwer/app.py` | 8080 | web page and API: `/read`, `/speak`, `/phrases`, `/enroll`, `/confirm`, `/health` |
| `serwer/worker_flare.py` | 8101 | English lips, list and free sentences |
| `serwer/worker_multi.py` | 8102 | Chinese, Russian and Polish lips |
| `serwer/worker_llm.py` | 8103 | suggestions and translation |
| `voice/unsaid_qwen_v3.py` | 8000 | English, Chinese and Russian voice |
| `serwer/worker_polski.py` | 8104 | Polish voice |
| `serwer/web/` | – | the web app and the open palm detector |
| `serwer/korpus.py` | – | search in a large set of everyday sentences |

All services listen only on the local machine.

## Run it

### Try the interface without a GPU

You need Python and `ffmpeg`. The models and the voice are fake in this mode.

```bash
cd serwer
pip install -r requirements.txt
python falszywe.py      # window 1: fake models and voice
python app.py           # window 2
```

Open `http://localhost:8080`. Run the tests with `python test_app.py`.

### Full version

You need Ubuntu and an NVIDIA GPU. We run it on an RTX 4090 with 48 GB of memory.

1. Create the environments `envs/{app,flare,multivsr,llm,voice,polski}` in one folder (`UNSAID_ROOT`). Package lists are in `serwer/requirements.txt`, `serwer/wdrozenie/` and `voice/requirements.txt`.
2. Download the models listed below and their code from their authors. We do not copy them here. Put weights in `w/` and code in `code/`. Build the sentence set with `python serwer/korpus.py buduj eng.tsv.bz2 korpus/korpus.npz`, using the English export from Tatoeba.
3. Start everything:

```bash
export UNSAID_ROOT=/path/to/unsaid
export UNSAID_GLOS=demo
export UNSAID_PROBKA_GLOSU=/path/to/voice.wav   # your own voice, 10–15 s
bash serwer/start.sh
```

4. Optional: prepare the audio in advance, so that sentences play at once.

```bash
$UNSAID_ROOT/envs/app/bin/python serwer/app.py prepare --voice demo --lang zh en ru pl
```

A browser allows the camera only on `localhost` or `https`. For a remote server use an SSH tunnel to port 8080.

## Models and data

"To check" means we could not confirm the licence from the files we have.

| What | Used for | Licence |
|---|---|---|
| FLARE | English lips | code MIT; weights MIT according to our notes |
| fairseq | runs FLARE | MIT |
| MultiVSR | Russian and Polish lips | to check, none stated according to our notes |
| VTP | visual features for MultiVSR | to check |
| CNVSRC 2025 baseline | Chinese lips | research use only, commercial limits; weights to check |
| USR 2 preprocessing | cutting out the mouth | to check |
| MediaPipe | face points and open palm | to check |
| Qwen3.5-4B | suggestions, scoring, translation | to check |
| Qwen2.5-1.5B | fast search for free sentences | to check |
| Qwen3-TTS 0.6B | voice | Apache 2.0 according to our notes |
| Chatterbox Multilingual | Polish voice | MIT according to our notes |
| OPUS-MT en-zh | backup translation | to check |
| Tatoeba English sentences | everyday sentences | CC BY 2.0 FR, credit: [tatoeba.org](https://tatoeba.org) |

Some parts do not allow commercial use. Check every licence before using Unsaid outside research.

## Privacy

- The microphone is not used while reading lips.
- The video is sent to the server only to read the sentence. The file is deleted right after that, also after an error.
- These stay on the server: sentence lists, generated audio, the voice sample, technical logs, and lip features if you teach the app a sentence. Lip features are not a video.
- Use only your own voice, or a voice whose owner agreed.
- `app.py` has no login. Do not open it to the internet.
- Never commit `dane/`, `logi/`, videos, voice samples or keys.

## More

- Project description: [English](docs/opis-en.md), [中文](docs/opis-zh.md)
- [Voice studio](voice/README.md)
- [User research and lip-reading research](reaserch/README.md)
- Built with help from Claude Code

## Team

LockedInBober
