# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import argparse
import logging
import tempfile
logging.getLogger('matplotlib').setLevel(logging.WARNING)
from typing import Optional

from fastapi import FastAPI, UploadFile, Form, File
from fastapi.responses import StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import numpy as np
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))
sys.path.append('{}/../../../third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import load_wav

app = FastAPI()
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])

# Flag to check if using CosyVoice3 (expects prompt_wav path)
is_cosyvoice3 = False


def generate_data(model_output):
    for i in model_output:
        tts_audio = (i['tts_speech'].numpy() * (2 ** 15)).astype(np.int16).tobytes()
        yield tts_audio


def collect_audio(model_output):
    """Collect all audio chunks into a single bytes object."""
    audio_chunks = []
    for i in model_output:
        tts_audio = (i['tts_speech'].numpy() * (2 ** 15)).astype(np.int16).tobytes()
        audio_chunks.append(tts_audio)
    return b"".join(audio_chunks)


class NormalizeTextRequest(BaseModel):
    text: str
    language: Optional[str] = None


@app.post("/normalize_text")
async def normalize_text(request: NormalizeTextRequest):
    normalized = cosyvoice.frontend.text_normalize(
        request.text,
        split=False,
        text_frontend=True,
    )
    return {"normalized_text": normalized}


@app.get("/inference_sft")
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form()):
    model_output = cosyvoice.inference_sft(tts_text, spk_id)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_zero_shot")
@app.post("/inference_zero_shot")
async def inference_zero_shot(
        tts_text: str = Form(),
        prompt_text: str = Form(),
        prompt_wav: UploadFile = File(),
        speed: float = Form(1.0),
):
    if is_cosyvoice3:
        # CosyVoice3 expects file path, not tensor
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(await prompt_wav.read())
            tmp_path = tmp.name
        try:
            model_output = cosyvoice.inference_zero_shot(
                tts_text,
                prompt_text,
                tmp_path,
                stream=False,
                speed=speed,
            )
            audio_data = collect_audio(model_output)
            return Response(content=audio_data, media_type="audio/pcm")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        prompt_speech_16k = load_wav(prompt_wav.file, 16000)
        model_output = cosyvoice.inference_zero_shot(
            tts_text,
            prompt_text,
            prompt_speech_16k,
            stream=False,
            speed=speed,
        )
        return StreamingResponse(generate_data(model_output))


@app.get("/inference_cross_lingual")
@app.post("/inference_cross_lingual")
async def inference_cross_lingual(
        tts_text: str = Form(),
        prompt_wav: UploadFile = File(),
        speed: float = Form(1.0),
):
    if is_cosyvoice3:
        # CosyVoice3 expects file path, not tensor
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(await prompt_wav.read())
            tmp_path = tmp.name
        try:
            model_output = cosyvoice.inference_cross_lingual(
                tts_text,
                tmp_path,
                stream=False,
                speed=speed,
            )
            audio_data = collect_audio(model_output)
            return Response(content=audio_data, media_type="audio/pcm")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        prompt_speech_16k = load_wav(prompt_wav.file, 16000)
        model_output = cosyvoice.inference_cross_lingual(
            tts_text,
            prompt_speech_16k,
            stream=False,
            speed=speed,
        )
        return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct")
@app.post("/inference_instruct")
async def inference_instruct(tts_text: str = Form(), spk_id: str = Form(), instruct_text: str = Form()):
    model_output = cosyvoice.inference_instruct(tts_text, spk_id, instruct_text)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct2")
@app.post("/inference_instruct2")
async def inference_instruct2(
        tts_text: str = Form(),
        instruct_text: str = Form(),
        prompt_wav: UploadFile = File(),
        speed: float = Form(1.0),
):
    if is_cosyvoice3:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(await prompt_wav.read())
            tmp_path = tmp.name
        try:
            model_output = cosyvoice.inference_instruct2(
                tts_text,
                instruct_text,
                tmp_path,
                stream=False,
                speed=speed,
            )
            audio_data = collect_audio(model_output)
            return Response(content=audio_data, media_type="audio/pcm")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        prompt_speech_16k = load_wav(prompt_wav.file, 16000)
        model_output = cosyvoice.inference_instruct2(
            tts_text,
            instruct_text,
            prompt_speech_16k,
            stream=False,
            speed=speed,
        )
        return StreamingResponse(generate_data(model_output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=50000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='iic/CosyVoice2-0.5B',
                        help='local path or modelscope repo id')
    args = parser.parse_args()
    cosyvoice = AutoModel(model_dir=args.model_dir)
    is_cosyvoice3 = cosyvoice.__class__.__name__ == "CosyVoice3"
    uvicorn.run(app, host="0.0.0.0", port=args.port)
