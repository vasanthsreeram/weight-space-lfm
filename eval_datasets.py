#!/usr/bin/env python3
import json
import math
import re
from datasets import load_dataset


SUPPORTED_IFEVAL = {
    "punctuation:no_comma",
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "length_constraints:number_paragraphs",
    "length_constraints:nth_paragraph_first_word",
    "keywords:forbidden_words",
    "keywords:existence",
    "keywords:frequency",
    "keywords:letter_frequency",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:constrained_response",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "change_case:capital_word_frequency",
    "startend:quotation",
    "startend:end_checker",
    "combination:two_responses",
    "combination:repeat_prompt",
}


def strip_thinking(text):
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    if "<think>" in text:
        return "", False
    return text.strip(), True


def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math(s):
    if s is None:
        return ""
    s = s.strip()
    s = s.replace("$", "").replace(",", "").replace("\\$", "").replace("\\%", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    if s.endswith("."):
        s = s[:-1]
    return s


def try_float(s):
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        den = float(m.group(3))
        if den != 0:
            sign = -1.0 if m.group(1) == "-" else 1.0
            return sign * float(m.group(2)) / den
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m:
        den = float(m.group(2))
        if den != 0:
            return float(m.group(1)) / den
    return None


def grade_math(response, gold):
    final, closed = strip_thinking(response)
    if not closed or not final:
        return False
    pred = extract_boxed(final)
    if pred is None:
        m = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", final)
        pred = m[-1] if m else ""
    np_ = normalize_math(pred)
    ng = normalize_math(gold)
    if not np_:
        return False
    if np_ == ng:
        return True
    fp, fg = try_float(np_), try_float(ng)
    if fp is not None and fg is not None:
        return math.isclose(fp, fg, rel_tol=1e-4, abs_tol=1e-4)
    return False


def compare_rel(val, target, rel):
    if rel == "at least":
        return val >= target
    if rel == "less than":
        return val < target
    if rel == "at most":
        return val <= target
    return val == target


def check_ifeval_instruction(text, iid, kw):
    if iid == "punctuation:no_comma":
        return "," not in text
    if iid == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", text)
        return compare_rel(len(words), kw["num_words"], kw["relation"])
    if iid == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        return compare_rel(len(sents), kw["num_sentences"], kw["relation"])
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in text.split("***") if p.strip()]
        return len(paras) == kw["num_paragraphs"]
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        n = kw["nth_paragraph"]
        if len(paras) != kw["num_paragraphs"] or n < 1 or n > len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[n - 1])
        return bool(words) and words[0].lower() == kw["first_word"].lower()
    if iid == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(r"\b" + re.escape(w.lower()) + r"\b", low) for w in kw["forbidden_words"])
    if iid == "keywords:existence":
        low = text.lower()
        return all(re.search(r"\b" + re.escape(w.lower()) + r"\b", low) is not None for w in kw["keywords"])
    if iid == "keywords:frequency":
        cnt = len(re.findall(r"\b" + re.escape(kw["keyword"].lower()) + r"\b", text.lower()))
        return compare_rel(cnt, kw["frequency"], kw["relation"])
    if iid == "keywords:letter_frequency":
        cnt = text.lower().count(kw["letter"].lower())
        return compare_rel(cnt, kw["let_frequency"], kw["let_relation"])
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", text)
        return len(bullets) == kw["num_bullets"]
    if iid == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", text)
        return len(hl) >= kw["num_highlights"]
    if iid == "detectable_format:title":
        return re.search(r"<<[^<>\n]+>>", text) is not None
    if iid == "detectable_format:json_format":
        s = text.strip()
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:multiple_sections":
        sp = kw["section_spliter"]
        secs = re.findall(r"\b" + re.escape(sp) + r"\s+\d+", text)
        return len(secs) >= kw["num_sections"]
    if iid == "detectable_format:constrained_response":
        s = text.strip()
        return any(opt in s for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_content:number_placeholders":
        ph = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(ph) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        marker = kw["postscript_marker"]
        pat = r"\b" + re.escape(marker).replace(r"\.", r"\.?\s*")
        return re.search(pat, text, flags=re.I) is not None
    if iid == "change_case:english_lowercase":
        return text == text.lower()
    if iid == "change_case:english_capital":
        return text == text.upper()
    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", text)
        caps = sum(1 for w in words if w.isupper() and len(w) > 1)
        return compare_rel(caps, kw["capital_frequency"], kw["capital_relation"])
    if iid == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if iid == "startend:end_checker":
        s = text.strip().strip('"').strip()
        return s.lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        return text.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    return False


def grade_ifeval(response, instruction_id_list, kwargs_list):
    final, closed = strip_thinking(response)
    if not closed or not final:
        return False
    for iid, kw in zip(instruction_id_list, kwargs_list):
        if not check_ifeval_instruction(final, iid, kw):
            return False
    return True


def make_tool_tasks(split):
    tools_spec = json.dumps([
        {"name": "book_flight", "parameters": {"origin": "3-letter IATA", "destination": "3-letter IATA", "passengers": "int", "max_price_usd": "int"}},
        {"name": "convert_units", "parameters": {"value": "number", "from_unit": "string", "to_unit": "string"}},
        {"name": "schedule_meeting", "parameters": {"title": "string", "duration_minutes": "int", "attendees": "list[string]"}},
        {"name": "query_inventory", "parameters": {"sku": "string", "warehouse": "string", "min_qty": "int"}},
    ])
    if split == "dev":
        cases = [
            ("Book flights from San Francisco (SFO) to Tokyo (HND) for 3 adults and 2 kids with a total cap of 4500 dollars.", "book_flight", {"origin": "SFO", "destination": "HND", "passengers": 5, "max_price_usd": 4500}),
            ("Convert 45 miles per hour plus 15 miles per hour into km/h.", "convert_units", {"value": 60, "from_unit": "mph", "to_unit": "km/h"}),
            ("Schedule a Design Review for 1.5 hours with alice@co.com and bob@co.com.", "schedule_meeting", {"title": "Design Review", "duration_minutes": 90, "attendees": ["alice@co.com", "bob@co.com"]}),
            ("Check warehouse WEST for SKU-404 ensuring at least 3 dozen units are available.", "query_inventory", {"sku": "SKU-404", "warehouse": "WEST", "min_qty": 36}),
            ("We need flights from JFK to LHR for 2 engineers and 1 PM, budget 2100 USD.", "book_flight", {"origin": "JFK", "destination": "LHR", "passengers": 3, "max_price_usd": 2100}),
            ("Convert 2.5 kilograms to grams.", "convert_units", {"value": 2.5, "from_unit": "kg", "to_unit": "g"}),
            ("Book a 45-minute Sprint Retro with dave@co.com, eva@co.com, and frank@co.com.", "schedule_meeting", {"title": "Sprint Retro", "duration_minutes": 45, "attendees": ["dave@co.com", "eva@co.com", "frank@co.com"]}),
            ("Query inventory in EAST for SKU-882 with minimum 5 boxes of 8 items each.", "query_inventory", {"sku": "SKU-882", "warehouse": "EAST", "min_qty": 40}),
            ("Find flights from LAX to SIN for 4 travelers, spend at most 800 per person total.", "book_flight", {"origin": "LAX", "destination": "SIN", "passengers": 4, "max_price_usd": 3200}),
            ("Convert 100 fahrenheit to celsius.", "convert_units", {"value": 100, "from_unit": "fahrenheit", "to_unit": "celsius"}),
            ("Set up a 2 hour Architecture Sync with kim@co.com.", "schedule_meeting", {"title": "Architecture Sync", "duration_minutes": 120, "attendees": ["kim@co.com"]}),
            ("Verify NORTH warehouse has at least 150 minus 25 units of SKU-119.", "query_inventory", {"sku": "SKU-119", "warehouse": "NORTH", "min_qty": 125}),
            ("Flights from ORD to CDG for 1 lead plus 5 analysts, max 6000 USD total.", "book_flight", {"origin": "ORD", "destination": "CDG", "passengers": 6, "max_price_usd": 6000}),
            ("Convert 12 inches to cm.", "convert_units", {"value": 12, "from_unit": "inches", "to_unit": "cm"}),
            ("Schedule Budget Check for half an hour with leo@co.com and mia@co.com.", "schedule_meeting", {"title": "Budget Check", "duration_minutes": 30, "attendees": ["leo@co.com", "mia@co.com"]}),
            ("Check SOUTH warehouse for SKU-777 needing 4 packs of 12 units.", "query_inventory", {"sku": "SKU-777", "warehouse": "SOUTH", "min_qty": 48}),
        ]
    else:
        cases = []
        origins = [("BOS", "FRA"), ("SEA", "NRT"), ("MIA", "MAD"), ("DEN", "AMS"), ("ATL", "DUB"), ("DFW", "ICN"), ("PHX", "ZRH"), ("MSP", "SYD"), ("DTW", "SIN"), ("CLT", "MUC")]
        for i, (o, d) in enumerate(origins):
            a, b, per = (i % 3) + 1, (i % 2) + 2, 500 + i * 50
            cases.append((f"Book flights from {o} to {d} for {a} managers and {b} devs with a max budget of {per} USD per person total.", "book_flight", {"origin": o, "destination": d, "passengers": a + b, "max_price_usd": (a + b) * per}))
        units = [(10, 5, "miles", "km"), (3, 7, "liters", "ml"), (25, 15, "meters", "feet"), (8, 4, "pounds", "kg"), (50, 25, "celsius", "fahrenheit"), (18, 6, "hours", "minutes"), (4, 9, "gallons", "liters"), (12, 8, "feet", "meters"), (30, 10, "knots", "mph"), (7, 13, "gb", "mb")]
        for x, y, fu, tu in units:
            cases.append((f"Convert {x} plus {y} {fu} into {tu}.", "convert_units", {"value": x + y, "from_unit": fu, "to_unit": tu}))
        titles = ["Q1 Planning", "Incident Review", "Security Audit", "Roadmap Sync", "Hiring Debrief", "API Walkthrough", "Release Triage", "Infra Review", "Data Sync", "Launch Prep"]
        for i, t in enumerate(titles):
            hrs = [0.5, 1, 1.5, 2, 2.5][i % 5]
            mins = int(hrs * 60)
            att = [f"u{i}@co.com", f"v{i}@co.com"]
            cases.append((f"Schedule {t} lasting {hrs} hours with {att[0]} and {att[1]}.", "schedule_meeting", {"title": t, "duration_minutes": mins, "attendees": att}))
        whs = ["WEST", "EAST", "NORTH", "SOUTH", "CENTRAL"]
        for i in range(10):
            sku = f"SKU-{200 + i * 17}"
            wh = whs[i % 5]
            crates, per = i + 2, 6 + (i % 4)
            cases.append((f"Check {wh} warehouse for {sku} needing at least {crates} crates of {per} units each.", "query_inventory", {"sku": sku, "warehouse": wh, "min_qty": crates * per}))
    items = []
    for idx, (q, tool, args) in enumerate(cases):
        prompt = (
            f"Available tools: {tools_spec}\n"
            f"Request: {q}\n"
            f'Respond with ONLY a single valid JSON object of the form {{"tool": "<name>", "arguments": {{...}}}}.'
        )
        items.append({"id": f"tooluse_{split}_{idx}", "task": "tooluse", "prompt": prompt, "gold": {"tool": tool, "arguments": args}})
    return items


def grade_tooluse(response, gold):
    final, closed = strip_thinking(response)
    if not closed or not final:
        return False
    s = final.strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False
    if not isinstance(obj, dict) or obj.get("tool") != gold["tool"]:
        return False
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False
    for k, v in gold["arguments"].items():
        if k not in args:
            return False
        got = args[k]
        if isinstance(v, (int, float)):
            try:
                if not math.isclose(float(got), float(v), rel_tol=1e-4, abs_tol=1e-4):
                    return False
            except Exception:
                return False
        elif isinstance(v, list):
            if not isinstance(got, list) or sorted(map(str, got)) != sorted(map(str, v)):
                return False
        else:
            if str(got).strip().lower() != str(v).strip().lower():
                return False
    return True


def build_split(split):
    items = []
    gsm_split = "train" if split == "dev" else "test"
    gsm_n = 24 if split == "dev" else 30
    gsm = load_dataset("openai/gsm8k", "main", split=gsm_split)
    for i in range(gsm_n):
        row = gsm[i]
        gold = row["answer"].split("####")[-1].strip()
        items.append({
            "id": f"gsm8k_{split}_{i}",
            "task": "gsm8k",
            "prompt": f"{row['question']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            "gold": gold,
        })
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m_start, m_n = (0, 24) if split == "dev" else (100, 30)
    for i in range(m_start, m_start + m_n):
        row = m500[i]
        items.append({
            "id": f"math500_{split}_{i}",
            "task": "math500",
            "prompt": f"{row['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            "gold": row["answer"],
            "level": row["level"],
        })
    ife = load_dataset("google/IFEval", split="train")
    valid_ife = [r for r in ife if all(iid in SUPPORTED_IFEVAL for iid in r["instruction_id_list"])]
    i_start, i_n = (0, 20) if split == "dev" else (100, 30)
    for i in range(i_start, i_start + i_n):
        row = valid_ife[i]
        items.append({
            "id": f"ifeval_{split}_{i}",
            "task": "ifeval",
            "prompt": row["prompt"],
            "instruction_id_list": row["instruction_id_list"],
            "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]],
        })
    items.extend(make_tool_tasks(split)[: (16 if split == "dev" else 30)])
    return items


def grade_item(item, response):
    t = item["task"]
    if t in ("gsm8k", "math500"):
        return grade_math(response, item["gold"])
    if t == "ifeval":
        return grade_ifeval(response, item["instruction_id_list"], item["kwargs"])
    if t == "tooluse":
        return grade_tooluse(response, item["gold"])
    return False
