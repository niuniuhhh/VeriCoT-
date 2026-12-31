# extract_100.py
import json

INPUT_PATH = "BioASQ-training12b/training12b_new.json"
OUTPUT_PATH = "BioASQ-training12b/training12b_100.json"
N = 100


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        questions = data.get("questions", data)
    else:
        questions = data

    subset = questions[:N]

    # 保留原有顶层结构
    if isinstance(data, dict) and "questions" in data:
        out = dict(data)
        out["questions"] = subset
    else:
        out = subset

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"原始共 {len(questions)} 条，已提取前 {len(subset)} 条，保存至 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
