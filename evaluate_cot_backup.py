# evaluate_cot_backup.py
import json
import os
import re
import z3
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-flash"
token_stats = {"prompt": 0, "completion": 0, "calls": 0}


def call_llm(messages, temperature=0.0, max_tokens=512):
    resp = client.chat.completions.create(
        model=MODEL, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    token_stats["prompt"] += resp.usage.prompt_tokens
    token_stats["completion"] += resp.usage.completion_tokens
    token_stats["calls"] += 1
    return resp.choices[0].message.content


class Vocabulary:
    def __init__(self):
        self.declarations = []

    def get_context(self):
        return "\n".join(self.declarations) if self.declarations else "(词汇表为空)"

    def add_declaration(self, d):
        d = d.strip()
        if d and d not in self.declarations:
            self.declarations.append(d)


def formalize_step(step_text, context, vocab):
    for attempt in range(3):
        prompt = f"""将以下推理步骤翻译为 SMT-LIB 一阶逻辑公式。

上下文：{context}

当前可用的逻辑词汇表：
{vocab.get_context()}

待翻译的推理步骤：{step_text}

严格要求：
1. DECLARE 部分：只写 (declare-sort ...) / (declare-const ...) / (declare-fun ...)。
   新实体先声明 sort，再声明 const；谓词用 declare-fun 声明，返回类型 Bool。
   示例：
   (declare-sort Entity 0)
   (declare-const A Entity)
   (declare-fun prop (Entity) Bool)
2. ASSERT 部分：只写一行 (assert <公式>)。
   - 原子公式用前缀形式：(prop A)。
   - 规则句用 (forall ((x Entity)) (=> ... ...))。
   - 一步只断言一个核心命题。
3. 输出格式严格如下，不要加任何解释文字：
DECLARE:
<声明行>
ASSERT:
(assert <公式>)"""
        raw = call_llm([{"role": "user", "content": prompt}])
        declare_part, assert_part = "", raw.strip()
        if "DECLARE:" in raw and "ASSERT:" in raw:
            declare_part = raw.split("DECLARE:")[1].split("ASSERT:")[0].strip()
            assert_part = raw.split("ASSERT:")[1].strip()
        for line in declare_part.split("\n"):
            if line.strip().startswith("(declare"):
                vocab.add_declaration(line.strip())
        assert_lines = [l.strip() for l in assert_part.split("\n") if l.strip().startswith("(assert")]
        if assert_lines:
            return assert_lines[0]
    return None


def smt_to_z3(smt_str):
    try:
        return z3.parse_smt2_string(smt_str)
    except Exception:
        return None


def check_relation(new_smt, existing_smt_list):
    solver = z3.Solver()
    for s in existing_smt_list:
        p = smt_to_z3(s)
        if p:
            solver.add(p)
    new_parsed = smt_to_z3(new_smt)
    if new_parsed is None:
        return "untranslatable"
    solver.push(); solver.add(new_parsed)
    if solver.check() == z3.unsat:
        solver.pop(); return "contradiction"
    solver.pop()
    solver.push(); solver.add(z3.Not(new_parsed))
    if solver.check() == z3.unsat:
        solver.pop(); return "entailed"
    solver.pop()
    return "neither"


def check_entailment(premises_smt, target_smt):
    solver = z3.Solver()
    for s in premises_smt:
        p = smt_to_z3(s)
        if p:
            solver.add(p)
    t = smt_to_z3(target_smt)
    if t is None:
        return False
    solver.push(); solver.add(z3.Not(t))
    r = solver.check()
    solver.pop()
    return r == z3.unsat


def check_premise_consistency(premise_smt, existing_smt_list):
    solver = z3.Solver()
    for s in existing_smt_list:
        p = smt_to_z3(s)
        if p:
            solver.add(p)
    p = smt_to_z3(premise_smt)
    if p is None:
        return False
    solver.add(p)
    return solver.check() == z3.sat


def generate_premises(step_text, context, existing_smt):
    prompt = f"""一个推理步骤无法从已有逻辑知识中被推出。请为该步骤生成支撑前提。

待支撑的推理步骤：{step_text}

源上下文：{context}

已确立的逻辑知识：
{chr(10).join(existing_smt) if existing_smt else '(空)'}

从三个来源生成前提，每行一条，严格以标签开头：
[CONTEXT] 前提内容
[COMMONSENSE] 前提内容
[PRIOR] 前提内容

只输出前提行，不要解释。"""
    return call_llm([{"role": "user", "content": prompt}])


def judge_premise(premise_text, source_doc, premise_type, existing_smt=None):
    if premise_type == "CONTEXT":
        prompt = f"""判断以下前提是否可从源文本中合理推断。

源文本：{source_doc}
前提：{premise_text}

最后一行只输出 yes 或 no。格式：
理由：<理由>
结论：yes 或 no"""
    elif premise_type == "COMMONSENSE":
        prompt = f"""判断以下常识前提在当前语境下是否可接受。

语境：{source_doc}
前提：{premise_text}

最后一行只输出 yes 或 no。格式：
理由：<理由>
结论：yes 或 no"""
    else:
        prompt = f"""判断以下前提是否与已确立知识一致。

已确立知识：{chr(10).join(existing_smt) if existing_smt else '(空)'}
前提：{premise_text}

最后一行只输出 yes 或 no。格式：
理由：<理由>
结论：yes 或 no"""
    raw = call_llm([{"role": "user", "content": prompt}], max_tokens=150).strip().lower()
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        if "yes" in last:
            return True
        if "no" in last:
            return False
    return raw.endswith("yes")


def verify_cot(cot_steps, context, source_doc):
    vocab = Vocabulary()
    existing_smt = []
    results = []
    for i, step in enumerate(cot_steps):
        smt = formalize_step(step, context, vocab)
        if smt is None:
            results.append({"step": i + 1, "status": "untranslatable"})
            continue
        relation = check_relation(smt, existing_smt)
        if relation == "entailed":
            existing_smt.append(smt)
            results.append({"step": i + 1, "status": "pass"})
        elif relation == "contradiction":
            results.append({"step": i + 1, "status": "contradiction"})
        elif relation == "untranslatable":
            results.append({"step": i + 1, "status": "untranslatable"})
        else:
            raw = generate_premises(step, context, existing_smt)
            accepted_smt, accepted_text = [], []
            for line in raw.strip().split("\n"):
                line = line.strip()
                if not line.startswith("["):
                    continue
                if line.startswith("[CONTEXT]"):
                    ptype, ptext = "CONTEXT", line[len("[CONTEXT]"):].strip()
                elif line.startswith("[COMMONSENSE]"):
                    ptype, ptext = "COMMONSENSE", line[len("[COMMONSENSE]"):].strip()
                elif line.startswith("[PRIOR]"):
                    ptype, ptext = "PRIOR", line[len("[PRIOR]"):].strip()
                else:
                    continue
                if not ptext:
                    continue
                psmt = formalize_step(ptext, context, vocab)
                if psmt is None:
                    continue
                if not check_premise_consistency(psmt, existing_smt):
                    continue
                if ptype == "PRIOR":
                    if check_relation(psmt, existing_smt) == "entailed":
                        accepted_smt.append(psmt); accepted_text.append(ptext)
                    continue
                if not judge_premise(ptext, source_doc, ptype, existing_smt):
                    continue
                accepted_smt.append(psmt); accepted_text.append(ptext)
            if accepted_smt and check_entailment(existing_smt + accepted_smt, smt):
                existing_smt.extend(accepted_smt)
                existing_smt.append(smt)
                results.append({"step": i + 1, "status": "pass", "premises": accepted_text})
            else:
                results.append({"step": i + 1, "status": "ungrounded"})
    return results


# ---------------- 答案提取与匹配 ----------------
def extract_answer_from_steps(steps):
    if not steps:
        return ""
    last = steps[-1]
    m = re.search(r"answer\s+is\s*[：:]?\s*(.+?)[\.。]?$", last, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return last.strip()


def normalize(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def match_answer(predicted, gold, qtype):
    if not predicted:
        return False
    p = normalize(predicted)
    if isinstance(gold, str):
        gold_list = [gold]
    elif isinstance(gold, list) and gold and isinstance(gold[0], list):
        gold_list = [x for sub in gold for x in sub]
    elif isinstance(gold, list):
        gold_list = gold
    else:
        gold_list = [str(gold)]

    if qtype == "yesno" or (gold_list and normalize(gold_list[0]) in ("yes", "no")):
        if "yes" in p and "no" not in p:
            return normalize(gold_list[0]) == "yes"
        if "no" in p and "yes" not in p:
            return normalize(gold_list[0]) == "no"
        return False

    for g in gold_list:
        gn = normalize(g)
        if gn and (gn in p or p in gn):
            return True
    return False


# ---------------- 主流程 ----------------
def main(input_path, result_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 兼容 dict 或 list
    if isinstance(data, dict):
        items = list(data.items())
    else:
        items = [(str(i), v) for i, v in enumerate(data)]

    total = pass_count = correct_count = vcar_count = 0
    skipped = 0
    details = {}

    for qid, item in items:
        steps = item.get("cot_steps", [])
        if len(steps) < 2:
            print(f"跳过 {qid}（cot_steps 不足 2 步）")
            skipped += 1
            continue

        print(f"\n验证 {qid}（{len(steps)} 步）")
        results = verify_cot(steps, item.get("body", ""), item.get("snippets_text", ""))
        verified = all(r["status"] == "pass" for r in results)

        predicted = item.get("predicted_answer") or extract_answer_from_steps(steps)
        gold = item.get("gold_answer")
        qtype = item.get("question_type", "")
        is_correct = match_answer(predicted, gold, qtype)

        total += 1
        if verified:
            pass_count += 1
        if is_correct:
            correct_count += 1
        if verified and is_correct:
            vcar_count += 1

        details[qid] = {
            "verified": verified,
            "correct": is_correct,
            "predicted_answer": predicted,
            "gold_answer": gold,
            "steps": results,
        }

    pass_rate = pass_count / total if total else 0
    precision = vcar_count / pass_count if pass_count else 0
    vcar = vcar_count / total if total else 0
    task_acc = correct_count / total if total else 0

    print(f"\n{'='*50}")
    print(f"Total: {total}（跳过 {skipped}）")
    print(f"Pass Rate: {pass_rate:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"VCAR:      {vcar:.4f}")
    print(f"Task Acc:  {task_acc:.4f}")
    print(f"Tokens: prompt={token_stats['prompt']}, completion={token_stats['completion']}, calls={token_stats['calls']}")
    print(f"{'='*50}")

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({
            "metrics": {
                "total": total,
                "skipped": skipped,
                "pass_rate": pass_rate,
                "precision": precision,
                "vcar": vcar,
                "task_acc": task_acc,
                "token_stats": token_stats,
            },
            "details": details,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main("cot_output_backup.json", "verification_results_backup_100.json")
