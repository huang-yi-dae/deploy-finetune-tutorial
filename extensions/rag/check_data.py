"""Check the active fine-tuning dataset without loading model weights."""

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


class CheckError(RuntimeError):
    """预检失败：只用一行说明，不打印 traceback。"""


def require(condition, message):
    # 不用 assert：python -O（或环境变量 PYTHONOPTIMIZE=1）会把 assert 整条移除，
    # 那样坏数据会静默"检查通过"并以 0 退出——正是本项目不许出现的假通过。
    if not condition:
        raise CheckError(message)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise CheckError(f"缺少文件：{path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckError(f"无法读取 {path.name}：{exc}") from exc


def main():
    import yaml

    config = yaml.safe_load((ROOT / "finetune.yaml").read_text(encoding="utf-8-sig"))

    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    data_dir = resolve(config["dataset_dir"])
    registry = read_json(data_dir / "dataset_info.json")
    require(config["dataset"] in registry, f"dataset_info.json 里没有 {config['dataset']}")
    entry = registry[config["dataset"]]
    require(
        entry["columns"] == {"prompt": "instruction", "query": "input", "response": "output"},
        "字段映射错误",
    )
    dataset_path = data_dir / entry["file_name"]
    for json_path in (data_dir / "dataset_info.json", dataset_path):
        require(
            not json_path.read_bytes().startswith(b"\xef\xbb\xbf"),
            f"框架数据文件必须无BOM：{json_path.name}",
        )
    data = read_json(dataset_path)
    require(isinstance(data, list) and bool(data), "数据应是非空JSON列表")
    manifest = read_json(data_dir / "manifest.json")
    require(len(data) == manifest["sample_count"], "条数与确认记录不一致")
    require(
        hashlib.sha256(dataset_path.read_bytes()).hexdigest() == manifest["dataset_sha256"],
        "JSON与确认版本不一致",
    )
    snapshot = data_dir / manifest["source_file"]
    require(
        hashlib.sha256(snapshot.read_bytes()).hexdigest() == manifest["snapshot_sha256"],
        "Markdown与确认版本不一致",
    )
    if config.get("max_samples") is not None:
        require(
            config["max_samples"] >= len(data), "max_samples会跳过部分已确认样本"
        )
    seen = set()
    for number, row in enumerate(data, 1):
        require(set(row) == {"instruction", "input", "output"}, str(number))
        require(
            all(isinstance(value, str) and value.strip() for value in row.values()),
            str(number),
        )
        require(row["input"].splitlines()[-1].startswith("user: "), str(number))
        require(all(part.strip() for part in row["output"].split("<切分>")), str(number))
        key = (row["instruction"], row["input"])
        require(key not in seen, f"输入重复：{number}")
        seen.add(key)

    from transformers import AutoTokenizer, Seq2SeqTrainingArguments
    from llamafactory.data.loader import _load_single_dataset
    from llamafactory.data.parser import get_dataset_list
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments

    # Exercise the same registry parser, file loader and Alpaca converter as training.
    # This catches platform-default encoding problems hidden by our utf-8-sig reader.
    attributes = get_dataset_list([config["dataset"]], str(data_dir))
    require(
        len(attributes) == 1 and attributes[0].response == "output",
        "框架解析出的数据集属性与配置不符",
    )
    data_args = DataArguments(
        template=config["template"], dataset=config["dataset"], dataset_dir=str(data_dir),
        preprocessing_num_workers=1, overwrite_cache=False,
    )
    model_args = ModelArguments(
        model_name_or_path=str(resolve(config["model_name_or_path"])), trust_remote_code=False
    )
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(ROOT / "output" / "preflight"), use_cpu=True, report_to="none"
    )
    aligned = _load_single_dataset(attributes[0], model_args, data_args, training_args)
    require(len(aligned) == len(data), "框架实际加载条数不一致")
    for original, converted in zip(data, aligned):
        require(
            converted["_prompt"]
            == [{"role": "user", "content": original["instruction"] + "\n" + original["input"]}],
            "框架输入映射不一致",
        )
        require(
            converted["_response"] == [{"role": "assistant", "content": original["output"]}],
            "框架答案映射不一致",
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(resolve(config["model_name_or_path"])), local_files_only=True
    )
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template=config["template"]))
    longest = 0
    for number, converted in enumerate(aligned, 1):
        inputs, labels = template.encode_oneturn(
            tokenizer, converted["_prompt"] + converted["_response"]
        )
        length = len(inputs) + len(labels) + 1
        require(
            bool(labels) and length <= config["cutoff_len"],
            f"样本{number}超长或答案为空：{length}",
        )
        longest = max(longest, length)
    print(
        f"检查通过：框架实际加载及字段映射{len(data)}条，最长{longest} tokens，"
        f"cutoff_len={config['cutoff_len']}。未加载权重、未微调。"
    )


def _harden_stdio():
    """Windows 控制台多为 GBK；输出被重定向时遇到 emoji 会抛 UnicodeEncodeError。"""
    import sys as _sys

    for stream in (_sys.stdout, _sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


if __name__ == "__main__":
    _harden_stdio()
    try:
        main()
    except CheckError as exc:
        print(f"预检失败：{exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # 框架、模型或配置缺失等环境问题：同样只报一行
        print(f"预检失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
