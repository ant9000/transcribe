# Transcribe - fast audio transcription

Quick and dirty Python script for audio transcription, using Cohere Transcribe-2.0 models:

- [Cohere Transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [Cohere Transcribe-2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

Both models are available under Apache 2.0 license.

# Installation

Using a virtualenv:

```
python3 -m venv venv
source venv/bin/activate
pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers"
```

If you plan to transcribe audio from videos, install also `torchcodec`:

```
pip install "torchcodec >= 0.3.0"
```

# Usage

Can be used from the command line as a standalone tool; see help with:

```
python3 transcribe.py --help
```

Transcribed texts are written together with the original input files, with .txt or .json extension depending on command line options.

Or can be used as a library in Python3 code:

```
from transcribe import transcribe

decoded = transcribe(audio)  # fast, no timestamps

accurate = transcribe(audio, fast=False) # accurate, but slower - uses a larger model

timestamped = transcribe(audio, tstamp=True) # returns a dict with both text and timestamped words
```
