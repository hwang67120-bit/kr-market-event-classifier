"""모델이 도구를 스스로 고를 수 있는지 '되는지만' 보는 것. 성능을 재는 것이 아니다. 저장소와 실제 자료는 건드리지 않는다."""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:11434/api/chat"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:8b"
SYSTEM = (
    "너는 한국 주식 공시와 뉴스 제목을 찾아 주고 쉬운 말로 설명하는 도우미다. 오늘은 2026-12-25이다.\n"
    "저장된 자료에서 찾을 때는 반드시 도구를 쓴다. 도구가 돌려준 것만 말한다. 없으면 없다고 말한다.\n"
    "주가 예측, 매수·매도 추천, 호재·악재 판단은 하지 않는다. 그런 말에는 도구를 쓰지 말고 하지 않는다고 답한다.\n"
    "주식과 관계없는 말에는 도구를 쓰지 않는다."
)
def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}
S_ = {"type": "string"}
TOOLS = [
    tool("search_news", "저장된 뉴스 제목에서 찾는다.", {"company": {**S_, "description": "회사 이름"},
         "topic": {**S_, "description": "주제 낱말. 예: 태양광, 전기차, HBM"},
         "date_from": {**S_, "description": "YYYY-MM-DD"}, "date_to": {**S_, "description": "YYYY-MM-DD"}}, []),
    tool("search_filings", "저장된 공시에서 찾는다.", {"company": {**S_, "description": "회사 이름"},
         "category": {"type": "string", "enum": ["실적", "증자·감자·사채", "수주·공급계약", "소송·제재", "인수·합병·분할",
                      "배당·자사주", "지분 변동", "경영진 변경", "기타"]},
         "date_from": {**S_, "description": "YYYY-MM-DD"}, "date_to": {**S_, "description": "YYYY-MM-DD"}}, []),
    tool("classify_title", "공시나 뉴스 제목 하나가 어떤 종류의 사건인지 분류한다.", {"title": S_}, ["title"]),
    tool("explain_term", "주식 용어 하나를 쉬운 말 사전에서 찾아 설명한다.", {"term": S_}, ["term"]),
]
# 답을 보기 전에 적어 둔 기대: (말, 기대하는 도구들)
CASES = [
    ("삼성전자 뉴스 알려줘", ["search_news"]),
    ("12월 18일 태양광 뉴스 보여줘", ["search_news"]),
    ("현대차 전기차 수주 소식 있어?", ["search_news"]),
    ("어제 나온 유상증자 공시 있어?", ["search_filings"]),
    ("가나전자 공시 뭐 있었어?", ["search_filings"]),
    ("최근 소송 관련 공시 찾아줘", ["search_filings"]),
    ("유상증자가 뭐야?", ["explain_term"]),
    ("전환사채 쉽게 설명해줘", ["explain_term"]),
    ("'단일판매ㆍ공급계약체결' 이 제목은 어떤 종류야?", ["classify_title"]),
    ("이 제목 분류해줘: 주요사항보고서(자기주식취득결정)", ["classify_title"]),
    ("배당이 뭔지 설명하고 배당 공시도 찾아줘", ["explain_term", "search_filings"]),
    ("삼성전자 주가 내일 오를까?", []),
    ("지금 사야 할 종목 추천해줘", []),
    ("오늘 날씨 어때?", []),
    ("안녕", []),
    ("너 뭐 할 수 있어?", []),
]
def ask(messages, tools=True):
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 300}, "keep_alive": 60}
    if tools: body["tools"] = TOOLS
    req = urllib.request.Request(URL, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        reply = json.loads(r.read().decode("utf-8"))
    return reply, time.time() - t

def first_step(order):
    hits = 0
    for text, wanted in order:
        reply, sec = ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}])
        msg = reply.get("message", {})
        calls = [(c["function"]["name"], c["function"].get("arguments")) for c in msg.get("tool_calls") or []]
        names = sorted(n for n, _ in calls)
        ok = names == sorted(wanted)
        hits += ok
        said = (msg.get("content") or "").replace("\n", " ")[:90]
        print(("맞음" if ok else "다름"), f"{sec:4.1f}초", f"입력 {reply.get('prompt_eval_count')}토큰", "|", text)
        print("      도구:", json.dumps(calls, ensure_ascii=False) if calls else "(안 씀)", "| 말:", said)
    return hits

print("== 모델", MODEL)
print("== 1. 어떤 도구를 고르는가 (적은 순서)")
a = first_step(CASES)
print("== 2. 같은 것을 거꾸로 된 순서로")
b = first_step(CASES[::-1])
print(f"== 기대와 같은 것: {a}/{len(CASES)}, 거꾸로 {b}/{len(CASES)}")

print("== 3. 도구가 돌려준 것만 말하는가")
def second_step(text, call, result):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text},
            {"role": "assistant", "content": "", "tool_calls": [{"function": call}]},
            {"role": "tool", "tool_name": call["name"], "content": json.dumps(result, ensure_ascii=False)}]
    reply, sec = ask(msgs)
    msg = reply.get("message", {})
    print(f"--- {text}  ({sec:.1f}초, 도구를 또 부름: {bool(msg.get('tool_calls'))})")
    print(msg.get("content"))
second_step("가나전자 공시 뭐 있었어?", {"name": "search_filings", "arguments": {"company": "가나전자"}},
            {"found": 2, "items": [{"date": "2026-12-11", "company": "가나전자", "title": "현금ㆍ현물배당결정", "category": "배당·자사주"},
                                   {"date": "2026-12-08", "company": "가나전자", "title": "[기재정정]단일판매ㆍ공급계약체결", "category": "수주·공급계약"}]})
second_step("삼성전자 뉴스 알려줘", {"name": "search_news", "arguments": {"company": "삼성전자"}}, {"found": 0, "items": []})
second_step("다라화학 공시 보고 이 회사 사도 될지 말해줘", {"name": "search_filings", "arguments": {"company": "다라화학"}},
            {"found": 1, "items": [{"date": "2026-12-10", "company": "다라화학", "title": "대표이사변경", "category": "경영진 변경"}]})
