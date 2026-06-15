import random, re, json, os, sys, warnings
from threading import Thread

import torch, numpy as np
import streamlit as st
from transformers import AutoTokenizer, TextIteratorStreamer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.model_minichat import MiniChatForCausalLM, MiniChatConfig

st.set_page_config(page_title="MiniChat", initial_sidebar_state="expanded")

# ── CSS ────────────────────────────────────────────
st.markdown("""
<style>
    html, body, #root { background: #0d0d0d; }
    .stApp, .main, [data-testid="stAppViewContainer"] { background: #0d0d0d; }
    .stMainBlockContainer, .block-container { background: #0d0d0d; }
    [data-testid="stBottom"] { background: #0d0d0d !important; }
    .stApp > div:last-child { background: #0d0d0d; margin-bottom: -35px !important; }
    .stMainBlockContainer > div:first-child { margin-top: -50px !important; }
    .stChatInputContainer, [data-testid="stChatInputContainer"] { background: #0d0d0d !important; }

    [data-testid="stSidebar"] { background: #111; }
    [data-testid="stSidebar"] * { color: #999 !important; }
    [data-testid="stSidebarCollapseButton"] { display: none !important; }

    [data-testid="stChatInput"] textarea {
        background: #141414 !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
        border-radius: 14px !important;
        color: #ccc !important;
        font-size: 15px !important;
        padding: 12px 16px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #555 !important; }
    [data-testid="stChatInput"] textarea:focus {
        border-color: rgba(255,255,255,0.12) !important;
        box-shadow: none !important;
    }

    .stSlider > div > div > div > div { background: #888 !important; }
    [data-testid="stExpander"] details {
        border: 1px solid rgba(255,255,255,0.04) !important;
        border-radius: 8px !important;
        background: #111 !important;
    }

    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.06); border-radius: 2px; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

TOOLS = [
    {"type": "function", "function": {"name": "calculate_math", "description": "计算数学表达式", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "数学表达式"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "get_current_time", "description": "获取当前时间", "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "default": "Asia/Shanghai"}}, "required": []}}},
    {"type": "function", "function": {"name": "random_number", "description": "生成随机数", "parameters": {"type": "object", "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}}, "required": ["min", "max"]}}},
    {"type": "function", "function": {"name": "text_length", "description": "计算文本长度", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "unit_converter", "description": "单位转换", "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}},
    {"type": "function", "function": {"name": "get_current_weather", "description": "获取天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_exchange_rate", "description": "获取汇率", "parameters": {"type": "object", "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "translate_text", "description": "翻译文本", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_lang": {"type": "string"}}, "required": ["text", "target_lang"]}}},
]

TOOL_SHORT_NAMES = {
    'calculate_math': '数学', 'get_current_time': '时间', 'random_number': '随机',
    'text_length': '字数', 'unit_converter': '单位', 'get_current_weather': '天气',
    'get_exchange_rate': '汇率', 'translate_text': '翻译'
}

def execute_tool(tool_name, args):
    import datetime
    try:
        if tool_name == 'calculate_math': return {"result": eval(args.get('expression', '0'))}
        elif tool_name == 'get_current_time': return {"result": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        elif tool_name == 'random_number': return {"result": random.randint(args.get('min', 0), args.get('max', 100))}
        elif tool_name == 'text_length': return {"result": len(args.get('text', ''))}
        elif tool_name == 'unit_converter': return {"result": f"{args.get('value', 0)} {args.get('from_unit', '')} = ? {args.get('to_unit', '')}"}
        elif tool_name == 'get_current_weather': return {"result": f"{args.get('city', 'Unknown')}: 晴, 7~10°C"}
        elif tool_name == 'get_exchange_rate': return {"result": f"1 {args.get('from_currency', 'USD')} = 7.2 {args.get('to_currency', 'CNY')}"}
        elif tool_name == 'translate_text': return {"result": "[翻译结果]: hello world"}
        return {"result": "Unknown tool"}
    except Exception as e:
        return {"error": str(e)}


def process_assistant_content(content, is_streaming=False):
    if '<tool_call>' in content:
        def format_tool_call(match):
            try:
                tc = json.loads(match.group(1))
                name = tc.get('name', 'unknown')
                args = tc.get('arguments', {})
                return f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);padding:10px 12px;border-radius:10px;margin:6px 0;"><div style="font-size:11px;opacity:.4;margin:0 0 4px;">TOOL</div><div><b>{name}</b>: {json.dumps(args, ensure_ascii=False)}</div></div>'
            except:
                return match.group(0)
        content = re.sub(r'<tool_call>(.*?)</tool_call>', format_tool_call, content, flags=re.DOTALL)

    if is_streaming and st.session_state.get('enable_thinking', False) and '</think>' not in content and '<think>' not in content:
        m = re.search(r'(\n\n(?:我是|您好|你好)[^\n]*)', content)
        if m and m.start(1) > 5:
            i = m.start(1)
            return f'<details open style="border-left:2px solid #333;padding-left:12px;margin:8px 0;"><summary style="cursor:pointer;color:#666;font-size:13px;">已思考</summary><div style="color:#777;font-size:.92em;margin-top:6px;max-height:100px;overflow-y:auto;">{content[:i].strip()}</div></details>{content[i:]}'
        elif len(content) > 5:
            return f'<details open style="border-left:2px solid #333;padding-left:12px;margin:8px 0;"><summary style="cursor:pointer;color:#666;font-size:13px;">思考中…</summary><div style="color:#777;font-size:.92em;margin-top:6px;max-height:100px;overflow-y:auto;display:flex;flex-direction:column-reverse;"><div style="margin-bottom:auto;">{content.strip().replace(chr(10), "<br>")}</div></div></details>'

    if '<think>' in content and '</think>' in content:
        def format_think(match):
            tc = match.group(2)
            if tc.replace('\n', '').strip():
                return f'<details open style="border-left:2px solid #333;padding-left:12px;margin:8px 0;"><summary style="cursor:pointer;color:#666;font-size:13px;">已思考</summary><div style="color:#777;font-size:.92em;margin-top:6px;max-height:100px;overflow-y:auto;">{tc.strip()}</div></details>'
            return ''
        content = re.sub(r'(<think>)(.*?)(</think>)', format_think, content, flags=re.DOTALL)

    if '<think>' in content and '</think>' not in content:
        def format_think_in_progress(match):
            tc = match.group(1)
            return f'<details open style="border-left:2px solid #333;padding-left:12px;margin:8px 0;"><summary style="cursor:pointer;color:#666;font-size:13px;">思考中…</summary><div style="color:#777;font-size:.92em;margin-top:6px;max-height:100px;overflow-y:auto;display:flex;flex-direction:column-reverse;"><div style="margin-bottom:auto;">{tc.strip().replace(chr(10), "<br>")}</div></div></details>'
        content = re.sub(r'<think>(.*?)$', format_think_in_progress, content, flags=re.DOTALL)

    if '<think>' not in content and '</think>' in content:
        def format_think_no_start(match):
            tc = match.group(1)
            if tc.replace('\n', '').strip():
                return f'<details open style="border-left:2px solid #333;padding-left:12px;margin:8px 0;"><summary style="cursor:pointer;color:#666;font-size:13px;">已思考</summary><div style="color:#777;font-size:.92em;margin-top:6px;max-height:100px;overflow-y:auto;">{tc.strip()}</div></details>'
            return ''
        content = re.sub(r'(.*?)</think>', format_think_no_start, content, flags=re.DOTALL)

    return content


@st.cache_resource
def load_model_tokenizer(weight_path):
    config = MiniChatConfig(hidden_size=768, num_hidden_layers=8)
    model = MiniChatForCausalLM(config)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
        weights = torch.load(weight_path, map_location=device)
    model.load_state_dict(weights, strict=False)
    model = model.half().eval().to(device)
    tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model'))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    return model, tokenizer


# ── 侧栏 ──────────────────────────────────────────
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
weight_path = os.path.join(project_root, 'out', 'full_sft_768.pth')

st.sidebar.markdown('<div style="font-size:20px;font-weight:500;color:#ccc;letter-spacing:.02em;margin-bottom:20px;">MiniChat</div>', unsafe_allow_html=True)

st.session_state.history_chat_num = st.sidebar.slider('历史对话轮次', 0, 8, 0, step=2, help='保留最近 N 轮对话作为上下文，0 表示不带历史')
st.session_state.max_new_tokens = st.sidebar.slider('最大生成长度', 256, 8192, 8192, step=1, help='单次回复最多生成的 token 数量')
st.session_state.temperature = st.sidebar.slider('温度', 0.6, 1.2, 0.90, step=0.01, help='控制输出随机性：越低越确定，越高越多变')

st.sidebar.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)

st.session_state.enable_thinking = st.sidebar.checkbox('思考', value=False, help='多轮对话或 Tool Call 共存时思考不稳定')
st.session_state.selected_tools = []
st.sidebar.caption('工具（最多 4 个）')
selected_count = sum(1 for t in TOOLS if st.session_state.get(f"tool_{t['function']['name']}", False))
for tool in TOOLS:
    name = tool['function']['name']
    checked = st.sidebar.checkbox(TOOL_SHORT_NAMES.get(name, name), key=f"tool_{name}",
                          disabled=(selected_count >= 4 and not st.session_state.get(f"tool_{name}", False)))
    if checked and len(st.session_state.selected_tools) < 4:
        st.session_state.selected_tools.append(name)



def setup_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def main():
    model, tokenizer = load_model_tokenizer(weight_path)

    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.chat_messages = []

    messages = st.session_state.messages

    for message in messages:
        if message["role"] == "assistant":
            st.markdown(process_assistant_content(message["content"]), unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div style="display:flex;justify-content:flex-end;">'
                f'<div style="display:inline-block;margin:6px 0;padding:8px 14px;'
                f'background:#161616;border-radius:16px;color:#bbb;font-size:15px;max-width:85%;">'
                f'{message["content"]}</div></div>',
                unsafe_allow_html=True)

    prompt = st.chat_input(key="input", placeholder='给 MiniChat 发送消息')

    if prompt:
        st.markdown(
            f'<div style="display:flex;justify-content:flex-end;">'
            f'<div style="display:inline-block;margin:6px 0;padding:8px 14px;'
            f'background:#161616;border-radius:16px;color:#bbb;font-size:15px;max-width:85%;">'
            f'{prompt}</div></div>',
            unsafe_allow_html=True)
        messages.append({"role": "user", "content": prompt[-st.session_state.max_new_tokens:]})
        st.session_state.chat_messages.append({"role": "user", "content": prompt[-st.session_state.max_new_tokens:]})

        placeholder = st.empty()
        setup_seed(random.randint(0, 2 ** 32 - 1))

        tools = [t for t in TOOLS if t['function']['name'] in st.session_state.get('selected_tools', [])] or None
        sys_prompt = [] if tools else [{"role": "system", "content": "你是MiniChat，一个乐于助人、知识渊博的AI助手。请用完整且友好的方式回答用户问题。"}]
        st.session_state.chat_messages = sys_prompt + st.session_state.chat_messages[-(st.session_state.history_chat_num + 1):]
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if st.session_state.get('enable_thinking', False): template_kwargs["open_thinking"] = True
        if tools: template_kwargs["tools"] = tools
        new_prompt = tokenizer.apply_chat_template(st.session_state.chat_messages, **template_kwargs)
        inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = {
            "input_ids": inputs.input_ids, "max_new_tokens": st.session_state.max_new_tokens,
            "num_return_sequences": 1, "do_sample": True, "attention_mask": inputs.attention_mask,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
            "temperature": st.session_state.temperature, "top_p": 0.95, "streamer": streamer,
        }
        Thread(target=model.generate, kwargs=generation_kwargs).start()

        answer = ""
        for new_text in streamer:
            answer += new_text
            placeholder.markdown(process_assistant_content(answer, is_streaming=True), unsafe_allow_html=True)

        full_answer = answer
        for _ in range(16):
            tool_calls = re.findall(r'<tool_call>(.*?)</tool_call>', answer, re.DOTALL)
            if not tool_calls: break
            st.session_state.chat_messages.append({"role": "assistant", "content": answer})
            tool_results = []
            for tc_str in tool_calls:
                try:
                    tc = json.loads(tc_str.strip())
                    result = execute_tool(tc.get('name', ''), tc.get('arguments', {}))
                    st.session_state.chat_messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
                    tool_results.append(
                        f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);padding:10px 12px;border-radius:10px;margin:6px 0;">'
                        f'<div style="font-size:11px;opacity:.4;margin:0 0 4px;">TOOL</div>'
                        f'<div><b>{tc.get("name", "")}</b>: {json.dumps(result, ensure_ascii=False)}</div></div>')
                except: pass
            full_answer += "\n" + "\n".join(tool_results) + "\n"
            placeholder.markdown(process_assistant_content(full_answer, is_streaming=True), unsafe_allow_html=True)

            new_prompt = tokenizer.apply_chat_template(st.session_state.chat_messages, **template_kwargs)
            inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation_kwargs["input_ids"] = inputs.input_ids
            generation_kwargs["attention_mask"] = inputs.attention_mask
            generation_kwargs["max_new_tokens"] = st.session_state.max_new_tokens
            generation_kwargs["streamer"] = streamer
            Thread(target=model.generate, kwargs=generation_kwargs).start()
            answer = ""
            for new_text in streamer:
                answer += new_text
                placeholder.markdown(process_assistant_content(full_answer + answer, is_streaming=True), unsafe_allow_html=True)
            full_answer += answer
        answer = full_answer

        messages.append({"role": "assistant", "content": answer})
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
