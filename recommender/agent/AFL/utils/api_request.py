import requests
import time

def api_request(system_prompt, user_prompt, args):
    model = (args.model or "").lower()

    if "gpt" in model:
        return gpt_api(system_prompt, user_prompt, args)
    elif "glm" in model:
        return glm_api(system_prompt, user_prompt, args)
    elif "qwen" in model:
        return qwen_api(system_prompt, user_prompt, args)
    elif "deepseek" in model:
        return deepseek_api(system_prompt, user_prompt, args)
    else:
        raise ValueError(f"Unsupported model: {args.model}")


def gpt_api(system_prompt, user_prompt, args):
    max_retry_num = args.max_retry_num
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}"
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": args.model,
        "messages": messages,
        # "temperature": args.temperature,
    }

    while max_retry_num >= 0:
        request_result = None
        try:
            request_result = requests.post(url, headers=headers, json=payload, timeout=120)
            result_json = request_result.json()
            if 'error' not in result_json:
                model_output = result_json['choices'][0]['message']['content']
                return model_output.strip()
            else:
                print("[warning] OpenAI error:", result_json.get("error"))
                max_retry_num -= 1
                time.sleep(2)
        except Exception as e:
            if request_result is not None:
                try:
                    print("[warning] OpenAI request_result =", request_result.json())
                except Exception:
                    print("[warning] OpenAI request_result (non-json) =", request_result.text)
            else:
                print("[warning] OpenAI request_result = NULL")
            print("[warning] OpenAI exception:", repr(e))
            max_retry_num -= 1
            time.sleep(2)
    return None


def qwen_api(system_prompt, user_prompt, args):
    """
    Qwen (DashScope) OpenAI-compatible Chat Completions API.

    Endpoint (compatible-mode):
      https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions

    Auth:
      Authorization: Bearer {args.api_key}

    args.model examples:
      qwen-turbo, qwen-plus, qwen-max, ...
    """
    max_retry_num = args.max_retry_num
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}",
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,

        # "max_tokens": 512,
    }

    while max_retry_num >= 0:
        request_result = None
        try:
            request_result = requests.post(url, headers=headers, json=payload, timeout=120)
            result_json = request_result.json()

            if "error" not in result_json:
                model_output = result_json["choices"][0]["message"]["content"]
                return model_output.strip()
            else:
                print("[warning] Qwen error:", result_json.get("error"))
                max_retry_num -= 1
                time.sleep(2)
        except Exception as e:
            if request_result is not None:
                try:
                    print("[warning] Qwen request_result =", request_result.json())
                except Exception:
                    print("[warning] Qwen request_result (non-json) =", request_result.text)
            else:
                print("[warning] Qwen request_result = NULL")
            print("[warning] Qwen exception:", repr(e))
            max_retry_num -= 1
            time.sleep(2)
    return None


def glm_api(system_prompt, user_prompt, args):
    """
    Zhipu BigModel Chat Completions API (OpenAI-like schema, but different base URL).
    """
    max_retry_num = args.max_retry_num
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}",
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "stream": False,
        "thinking": {"type": "disabled"},
        "do_sample": True,
        "top_p": 0.95,
        "tool_stream": False,
        "response_format": {"type": "text"},
    }

    while max_retry_num >= 0:
        request_result = None
        try:
            request_result = requests.post(url, headers=headers, json=payload, timeout=120)
            result_json = request_result.json()

            if "error" not in result_json:
                model_output = result_json["choices"][0]["message"]["content"]
                return model_output.strip()
            else:
                print("[warning] GLM error:", result_json.get("error"))
                max_retry_num -= 1
                time.sleep(2)
        except Exception as e:
            if request_result is not None:
                try:
                    print("[warning] GLM request_result =", request_result.json())
                except Exception:
                    print("[warning] GLM request_result (non-json) =", request_result.text)
            else:
                print("[warning] GLM request_result = NULL")
            print("[warning] GLM exception:", repr(e))
            max_retry_num -= 1
            time.sleep(2)
    return None

def deepseek_api(system_prompt, user_prompt, args):
    max_retry_num = args.max_retry_num
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}",
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
    }

    while max_retry_num >= 0:
        request_result = None
        try:
            request_result = requests.post(url, headers=headers, json=payload, timeout=120)
            result_json = request_result.json()

            if "error" not in result_json:
                model_output = result_json["choices"][0]["message"]["content"]
                return model_output.strip()
            else:
                print("[warning] DeepSeek error:", result_json.get("error"))
                max_retry_num -= 1
                time.sleep(2)
        except Exception as e:
            if request_result is not None:
                try:
                    print("[warning] DeepSeek request_result =", request_result.json())
                except Exception:
                    print("[warning] DeepSeek request_result (non-json) =", request_result.text)
            else:
                print("[warning] DeepSeek request_result = NULL")
            print("[warning] DeepSeek exception:", repr(e))
            max_retry_num -= 1
            time.sleep(2)
    return None


# import requests
# import time

# def api_request(system_prompt, user_prompt, args):
#     if "gpt" in args.model:
#         return gpt_api(system_prompt, user_prompt, args)
#     else:
#         raise ValueError(f"Unsupported model: {args.model}") 



# def gpt_api(system_prompt, user_prompt, args):
#     max_retry_num = args.max_retry_num
#     url = "https://api.openai.com/v1/chat/completions"
#     headers = {
#         "Content-Type": "application/json",
#         "Authorization": f"Bearer {args.api_key}"
#     }
    
#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_prompt},
#     ]

#     payload = {
#         "model": args.model, 
#         "messages": messages,
#         "temperature": args.temperature,
#     }
#     while max_retry_num >= 0:
#         request_result = None
#         try:
#             request_result = requests.post(url, headers=headers, json=payload)
#             result_json = request_result.json()
#             if 'error' not in result_json: 
#                 model_output = result_json['choices'][0]['message']['content']
#                 return model_output.strip()
#             else:
#                 max_retry_num -= 1
#         except:
#             if request_result is not None:
#                 print("[warning]request_result = ", request_result.json())
#                 time.sleep(2)
#             else:
#                 print("[warning]request_result = NULL")
#             max_retry_num -= 1
#     return None




            
