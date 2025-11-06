import os
from openai import OpenAI
import base64
import time
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Union, List
from datetime import datetime


def encode_image(image_path: str) -> str:
    """将本地图片编码为Base64字符串"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def _call_qwen3vl_impl(
    image_path: str,
    prompt: str,
    stream: bool = True,
    enable_thinking: bool = False,
    thinking_budget: int = 81920,
    extra_params: Optional[Dict[str, Any]] = None
) -> Union[str, None]:

    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    if image_path.startswith(("http://", "https://")):
        image_url = image_path
    else:
        image_data = encode_image(image_path)
        image_url = f"data:image/png;base64,{image_data}"
    
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]
    
    request_params = {
        "model": "qwen3-vl-plus-2025-09-23",
        "messages": messages,
        "stream": stream
    }
    
    if enable_thinking:
        request_params["extra_body"] = {
            "enable_thinking": True,
            "thinking_budget": thinking_budget
        }
    
    if stream:
        request_params["stream_options"] = {"include_usage": True}
    
    if extra_params:
        request_params.update(extra_params)
    
    response = client.chat.completions.create(**request_params)
    
    if stream:
        return _handle_qwen3vl_stream_response(response, enable_thinking)
    else:
        return response.choices[0].message.content

def _call_deepseekvl2_impl(
    image_path: str,
    prompt: str,
    stream: bool = True,
    enable_thinking: bool = False,
    thinking_budget: int = 81920,
    extra_params: Optional[Dict[str, Any]] = None
) -> Union[str, None]:

    client = OpenAI(
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url="https://api.siliconflow.cn/v1"
    )
    
    if image_path.startswith(("http://", "https://")):
        image_url = image_path
    else:
        image_data = encode_image(image_path)
        image_url = f"data:image/png;base64,{image_data}"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]
    
    request_params = {
        "model": "deepseek-ai/deepseek-vl2",
        "messages": messages,
        "stream": stream
    }
    
    if extra_params:
        request_params.update(extra_params)
    
    response = client.chat.completions.create(**request_params)
    
    if stream:
        return _handle_deepseekvl2_stream_response(response)
    else:
        return response.choices[0].message.content

def _handle_qwen3vl_stream_response(completion, enable_thinking: bool):
    reasoning_content = ""
    answer_content = ""
    is_answering = False
    
    if enable_thinking:
        print("\n" + "=" * 20 + "思考过程" + "=" * 20 + "\n")
    
    for chunk in completion:
        if not chunk.choices:
            print("\n\nUsage:")
            print(chunk.usage)
        else:
            delta = chunk.choices[0].delta
            
            if enable_thinking and hasattr(delta, 'reasoning_content') and delta.reasoning_content is not None:
                print(delta.reasoning_content, end='', flush=True)
                reasoning_content += delta.reasoning_content
            else:
                if delta.content and not is_answering:
                    print("\n" + "=" * 20 + "完整回复" + "=" * 20 + "\n")
                    is_answering = True
                
                if delta.content:
                    print(delta.content, end='', flush=True)
                    answer_content += delta.content
    print("\n")
    return None

def _handle_deepseekvl2_stream_response(completion):
    """处理DeepSeek-VL2的流式响应"""
    answer_content = ""
    for chunk in completion:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end='', flush=True)
                answer_content += delta.content
    print("\n")
    return None

MODEL_REGISTRY: Dict[str, Callable] = {
    "qwen3vl": _call_qwen3vl_impl,
    "deepseekvl2": _call_deepseekvl2_impl,
    # "your_new_model": _call_your_new_model_impl,
}

def call_vision_model(
    model_name: str,
    image_path: str,
    prompt: str,
    stream: bool = True,
    enable_thinking: bool = False,
    thinking_budget: int = 81920,
    extra_params: Optional[Dict[str, Any]] = None
) -> Union[str, None]:
    
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"不支持的模型: {model_name}. "
            f"支持的模型: {list(MODEL_REGISTRY.keys())}"
        )
    
    model_impl_func = MODEL_REGISTRY[model_name]
    
    # 准备函数参数
    kwargs = {
        "image_path": image_path,
        "prompt": prompt,
        "stream": stream,
        "enable_thinking": enable_thinking,
        "thinking_budget": thinking_budget,
        "extra_params": extra_params
    }
    return model_impl_func(**kwargs)

def call_qwen3vl(
    image_path: str,
    prompt: str,
    stream: bool = True,
    enable_thinking: bool = True,
    thinking_budget: int = 81920
):
    return call_vision_model(
        model_name="qwen3vl",
        image_path=image_path,
        prompt=prompt,
        stream=stream,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget
    )

def call_deepseekvl2(
    image_path: str,
    prompt: str,
    stream: bool = True,
):
    return call_vision_model(
        model_name="deepseekvl2",
        image_path=image_path,
        prompt=prompt,
        stream=stream
    )