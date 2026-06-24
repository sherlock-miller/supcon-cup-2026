"""分析6.24测试截图 — 重点看失败原因"""
import os, json, base64, time, requests

API_KEY = "ark-a73d32ae-9cae-42a7-97bc-d5700f069306-e5ac6"
MODEL = "ep-20260527110933-btjkj"
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
IMG_DIR = r"E:\claude code\中控杯\平台中的测试图片及识别结果截图\6.24测试结果截图"

PROMPT = """分析这张竞赛平台测试截图。截图包含题图（左/上）和识别结果面板（右/下）。

请回答：
1. 这是什么题型(classify/detect/ocr)和难度(L1/L2/L3)？
2. 题图内容是什么？（分类：什么场景？检测：有哪些目标物体？OCR：有什么文字？）
3. 识别结果面板显示什么？得分多少？如果失败，错误码是什么？
4. 分析成功或失败的原因——重点关注失败案例的根因。

用中文回答，简洁准确。"""

def analyze(path):
    with open(path,"rb") as f: b64 = base64.b64encode(f.read()).decode()
    payload = {"model":MODEL,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":f"data:image/png;base64,{b64}"}},{"type":"text","text":PROMPT}]}],"max_tokens":1500}
    r = requests.post(f"{BASE_URL}/chat/completions",json=payload,headers={"Authorization":f"Bearer {API_KEY}","Content-Type":"application/json"},timeout=120)
    return r.json()["choices"][0]["message"]["content"] if r.status_code==200 else f"ERR:{r.status_code}"

files = sorted(os.listdir(IMG_DIR))
for f in files:
    path = os.path.join(IMG_DIR, f)
    print(f"\n{'='*50}\n{f} ({os.path.getsize(path)/1024:.0f}KB)\n{'='*50}")
    try:
        result = analyze(path)
        print(result)
    except Exception as e:
        print(f"FAIL: {e}")
    time.sleep(1.5)
print("\n完成")
