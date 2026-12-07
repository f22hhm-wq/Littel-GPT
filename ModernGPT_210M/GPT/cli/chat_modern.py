"""Interactive and single-shot CLI chat entrypoint for the 210M ModernGPT checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

import torch

from GPT.models.modern_gpt import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    DEFAULT_SYSTEM_PROMPT,
    EOS_TOKEN,
    EOT_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ModernGPT,
    ModernGPTConfig,
    load_modern_tokenizer,
)
from GPT.training.llm_papers_sft import is_corrupted_tounicode
from GPT.retrieval.paper_qa import _relevant_excerpt, retrieve_papers
from GPT.retrieval.stage3_evidence import compact

DEFAULT_RUN_DIR = Path("GPT/runs/modern_210m_v1")
DEFAULT_INDEX = Path("GPT/paper_index.json")
COURSE_INDEX = Path("GPT/paper_index_train.json")
CKPT_PRESETS = ("sft_llm", "sft", "sft_lora", "dpo", "dpo_llm")
NO_EVIDENCE = "未在已收录论文片段中找到足够依据，所给资料未提及该问题。"


@dataclass
class EvidenceTurn:
    question: str = ""
    hits: list[dict[str, Any]] = field(default_factory=list)
    cited: tuple[int, ...] = ()

    def clear(self) -> None:
        self.question = ""
        self.hits = []
        self.cited = ()


def resolve_modern_artifacts(run_dir: Path, ckpt: str = "sft_llm") -> tuple[Path, Path]:
    """Resolve the ModernGPT checkpoint path and matching tokenizer.json."""
    candidate = Path(ckpt)
    if candidate.is_file():
        ckpt_path = candidate
    else:
        ckpt_path = run_dir / ckpt / "best.pt"
        if not ckpt_path.is_file():
            ckpt_path = run_dir / ckpt / "final.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{ckpt_path}")

    tok_candidates = [run_dir / "tokenizer/tokenizer.json", ckpt_path.parent / "tokenizer.json"]
    for tok_path in tok_candidates:
        if tok_path.is_file():
            return ckpt_path, tok_path
    raise FileNotFoundError(f"找不到 tokenizer.json（已检查 {[str(p) for p in tok_candidates]}）")


def load_modern_assistant(
    ckpt_path: Path,
    tokenizer_path: Path,
    device: str = "auto",
) -> tuple[ModernGPT, Any, torch.device]:
    """Load a trained ModernGPT checkpoint and ByteLevel BPE tokenizer onto device."""
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    tok = load_modern_tokenizer(tokenizer_path)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    state = next(
        (ckpt[k] for k in ("model_state_dict", "model_state", "model", "state_dict") if k in ckpt),
        None,
    )
    if state is None:
        raise KeyError(f"Checkpoint 缺少模型权重键：{list(ckpt.keys())}")
    model = ModernGPT(ModernGPTConfig(**ckpt["config"])).to(dev)
    model.load_state_dict(state)
    model.eval()
    return model, tok, dev


_QUERY_WRAPPER_RE = re.compile(r"(请仅依据|根据文献|依据文献|根据材料|根据课件|文献里|论文中|材料里|课件里|给出的|提到的|请问|请说明|请解释)")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_ABSTENTION_RE = re.compile(r"^(?:未在.{0,30}找到|资料(?:中)?(?:没有|未)|所给资料(?:没有|未)|文献(?:中)?(?:没有|未))")
_PAGE_QUERY_RE = re.compile(r"^(?:请问)?(?:来源(?:页码)?|出处|页码|(?:刚才(?:那段|的回答)?|上一轮|上一条|这段|这个|该回答|这条|依据|引用).*?(?:哪一页|哪页|第几页|页码|出处|哪篇(?:论文|文献))|在哪一?页|第几页)[？?。！!]*$")
_EVIDENCE_FOLLOWUP_RE = re.compile(r"^(?:那|那么|所以|刚才|你刚才|这(?:段|个|里|两种|两者)|它|具体|为什么|还有|可以举例|举个例子|能举个例子)")
_TD_SIGN_ENQUIRY = re.compile(r"(?:TD误差(?:δt?)?|δt?|误差)(?:若|如果|是|为|等于)?(正(?:数)?|负(?:数)?|零|(?:大于|小于|[><=])0|0(?![.\d]))", re.I)
_TD_OCR_UPDATE = re.compile(r"vt\+1st=vtst\+αtst\(rt\+1\+γvtst\+1\)-vtst")


def _clean_snippet(text: str) -> str:
    """Trim leading mid-sentence fragments and trailing copyright footers across chunk boundaries."""
    s = re.sub(r"^(?:[A-Za-z0-9\s,\-]{1,24}[)）]\s*|[\u4e00-\u9fffA-Za-z0-9]{1,8}[。；！]\s*|[a-z]{1,8}\s+)", "", text.strip())
    s = re.sub(r"(?:卷\d+[：:]前沿综述.*|C\s*C\s*L\s*2\s*0\s*2\s*[34].*)$", "", s, flags=re.DOTALL).strip()
    return s or text.strip()


def _is_low_info_chunk(text: str, *, asks_overview: bool) -> bool:
    """Skip TOC dot leaders, numeric chart axes, and author/copyright-only snippets when answering technical queries."""
    t = text.strip()
    if len(t) < 60 or t.count(". .") >= 3 or "目录" in t[:25]:
        return True
    zh = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    ascii_alpha = sum(1 for c in t if c.isascii() and c.isalpha())
    digits = sum(1 for c in t if c.isdigit())
    if zh < 25 or (digits > zh * 0.45 and "图" not in t[:20]):
        return True
    if not asks_overview and ascii_alpha > zh * 1.2:
        return True
    if not asks_overview and (
        "高瓴人工智能学院" in t[:120]
        or "@ruc.edu.cn" in t[:160]
        or "@pku.edu.cn" in t[:160]
        or "对于希望系统学习大语言模型技术的读者" in t[:120]
        or "， ，" in t[:160]
        or ", ," in t[:160]
        or ("重点实验室" in t[:160] and zh < 140)
        or ("本文旨在回顾" in t[:180] and zh < 140)
    ):
        return True
    if not asks_overview and re.match(r"^[。；，\s]*[^\u4e00-\u9fff]{0,20}(?:针对这些不足|此外|同时)", t[:40]) and t.count("et al.") >= 2:
        return True
    return False


def _paper_title_overlap(question: str, paper_name: str) -> int:
    stem = re.sub(r"^\d+_(?:RUCAIBox|FudanNLP|NiuTrans|CCL\d+)_", "", paper_name[:-4] if paper_name.lower().endswith(".pdf") else paper_name)
    for generic in ("大语言模型", "大模型", "大规模语言模型", "中文版", "第二版", "综述", "概述", "简述"):
        stem = stem.replace(generic, "")
    q_clean = re.sub(r"[\s_，。？！?!、]", "", question)
    s_clean = re.sub(r"[\s_]", "", stem)
    grams = {s_clean[i : i + 3] for i in range(max(0, len(s_clean) - 2))}
    return sum(1 for g in grams if g in q_clean)


def build_rag_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    top_k: int = 2,
    snippet_chars: int = 600,
    min_score_override: float | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve matching paper chunks with BM25 + paper-title routing and format a grounded RAG prompt."""
    clean_chunks = [c for c in chunks if not is_corrupted_tounicode(str(c.get("text", "")))]
    search_q = _QUERY_WRAPPER_RE.sub("", question).strip() or question.strip()
    default_min = 17.0 if len(clean_chunks) >= 50 else 0.1
    min_score = default_min if min_score_override is None else min_score_override
    asks_overview = bool(re.search(r"(主要贡献|主要内容|主要讲|概述|总结|介绍这篇文章|这篇文章|这篇论文|这篇综述|核心研究|讲了哪些)", question))

    paper_scores: dict[str, int] = {}
    for ch in clean_chunks:
        pname = str(ch.get("paper", ""))
        if pname and pname not in paper_scores:
            ov = _paper_title_overlap(question, pname)
            if ov >= 2:
                paper_scores[pname] = ov

    if paper_scores and asks_overview:
        best_paper = max(paper_scores, key=lambda k: paper_scores[k])
        target_chunks = [c for c in clean_chunks if c.get("paper") == best_paper]
        ranked = sorted(target_chunks, key=lambda c: (int(c.get("page", 999)), len(str(c.get("text", ""))) * -1))
    else:
        raw_hits = retrieve_papers(search_q, clean_chunks, top_k=max(top_k * 4, 8), min_score=min_score)
        if raw_hits and len(raw_hits) < top_k and min_score > default_min:
            raw_hits = retrieve_papers(search_q, clean_chunks, top_k=max(top_k * 4, 8), min_score=default_min)
        if paper_scores and len(clean_chunks) >= 50:
            best_paper = max(paper_scores, key=lambda k: paper_scores[k])
            for h in raw_hits:
                if h.get("paper") == best_paper:
                    h["score"] = float(h.get("score", 0.0)) + 4.0
            raw_hits.sort(key=lambda h: float(h.get("score", 0.0)), reverse=True)
        filtered = [h for h in raw_hits if not _is_low_info_chunk(str(h.get("text", "")), asks_overview=asks_overview)]
        ranked = filtered + [h for h in raw_hits if h not in filtered]

    hits = []
    seen = set()
    for hit in ranked:
        page_key = hit.get("paper"), hit.get("page")
        if page_key in seen:
            continue
        seen.add(page_key)
        snippet = _relevant_excerpt(_clean_snippet(str(hit.get("text", ""))), search_q, snippet_chars)
        if snippet.strip():
            hits.append({**hit, "snippet": snippet[:snippet_chars]})
        if len(hits) == top_k:
            break

    if not hits:
        return "", []
    return _format_rag_prompt(question, hits), hits


def _format_rag_prompt(question: str, hits: list[dict[str, Any]]) -> str:
    ctx_lines = [
        f"[{idx}] 《{hit['paper']}》第{hit['page']}页：\n{hit['snippet']}"
        for idx, hit in enumerate(hits, 1)
    ]
    return (
        "请仅依据以下检索文献片段回答问题并标注出处[1]；若资料未提及请明确说明。\n"
        + "\n".join(ctx_lines)
        + f"\n\n问题：{question.strip()}\n请先给结论，再用材料中的具体事实说明理由。"
    )


def _source_lines(turn: EvidenceTurn) -> str:
    numbers = turn.cited or tuple(range(1, len(turn.hits) + 1))
    heading = "回答引用的页码" if turn.cited else "检索到的页码（回答未确认引用）"
    lines = [
        f"[{number}] 《{turn.hits[number - 1]['paper']}》第{turn.hits[number - 1]['page']}页"
        for number in numbers
    ]
    return "\n".join([heading, *lines])


def _td_direction(question: str, topic: str, hits: list[dict[str, Any]]) -> tuple[str, int] | None:
    current = compact(question)
    if not re.search(r"TD误差|时序差分", compact(topic + question), re.I):
        return None
    rate = r"(?:学习率|αt?)"
    if (re.search(rate + r"(?:[=<>≤≥]|为|是|等于|小于|大于等于|小于等于)?(?:-|负)", current)
            or re.search(rate + r"(?:[=<≤≥]|为|是|等于|小于|大于等于|小于等于)(?:0(?:\.0+)?(?![.\d])|零)", current)
            or re.search(r"(?:正(?:数)?(?:还是|或)负|负(?:数)?(?:还是|或)正)", current)):
        return None
    if not re.search(r"价值|估计|上调|下调|变大|变小|更新|怎么办|会怎样|会如何|呢", current):
        return None
    if re.search(r"多少|具体数值|算出|求出", current):
        return None
    signs = {
        1 if "正" in word or word in {">0", "大于0"}
        else -1 if "负" in word or word in {"<0", "小于0"} else 0
        for word in _TD_SIGN_ENQUIRY.findall(current)
    }
    if len(signs) != 1:
        return None
    for number, hit in enumerate(hits, 1):
        text = compact(hit["text"])
        if "TD误差" not in text or not _TD_OCR_UPDATE.search(text):
            continue
        sign = signs.pop()
        result, change = {
            1: ("会上调当前状态的价值估计", "为正"),
            -1: ("会下调当前状态的价值估计", "为负"),
            0: ("当前状态的价值估计保持不变", "为零"),
        }[sign]
        return (
            f"{result}。按课件的一步 TD 更新式，"
            f"V_new = V_old + αδ，其中 α 是学习率，δ 是 TD 误差。"
            f"因为 α > 0，更新量 αδ 与 δ 同号，这里的更新量{change}。[{number}]",
            number,
        )
    return None


def generate_reply(
    model: ModernGPT,
    tok: Any,
    turns: list[tuple[str, str | None]],
    *,
    device: torch.device,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = 160,
    temperature: float = 0.25,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 6,
) -> str:
    """Encode multi-turn dialogue history and generate the next assistant reply."""
    bos_id = int(tok.token_to_id(BOS_TOKEN))
    sys_id = int(tok.token_to_id(SYSTEM_TOKEN))
    usr_id = int(tok.token_to_id(USER_TOKEN))
    ast_id = int(tok.token_to_id(ASSISTANT_TOKEN))
    eot_id = int(tok.token_to_id(EOT_TOKEN))

    ids: list[int] = [bos_id]
    if system_prompt:
        ids.extend([sys_id, *tok.encode(system_prompt.strip()).ids, eot_id])
    for user_text, assistant_text in turns:
        ids.extend([usr_id, *tok.encode(user_text.strip()).ids, eot_id])
        if assistant_text is not None:
            ids.extend([ast_id, *tok.encode(assistant_text.strip()).ids, eot_id])
    ids.append(ast_id)

    out_ids = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        stop_ids={eot_id},
        device=device,
    )
    return tok.decode(out_ids, skip_special_tokens=True).strip()


_GREETING_RESETS = frozenset({"你好", "你好！", "你好呀", "您好", "嗨", "早上好"})
_CATALOG_QUERY_RE = re.compile(
    r"^(?:"
    r"(?:你|这里|本地|库里|文献库|资料库)?(?:一共)?(?:收录了?|包含|有)?(?:哪些|什么|多少篇?)(?:文献|论文|资料|书籍|课件)"
    r"|(?:文献|论文|资料|课件)(?:库)?(?:里)?(?:都)?有(?:哪些|什么)"
    r"|(?:请|帮我)?(?:列出|展示|看看|查看|打印|枚举)(?:一下)?(?:所有|全部|已收录的?)?(?:文献|论文|资料|书籍|书目)"
    r"|(?:文献|论文)(?:列表|目录)"
    r")[？?。!！]*$"
)
_OFFLINE_REALTIME_RE = re.compile(r"(天气|气温|下雨|几点|几号|星期几|股市|行情|票价|比分|汇率|新闻)")
_DOC_INTENT_RE = re.compile(r"(文献里|论文里|资料里|材料里|依据文献|根据文献|论文中|文献中)")
_FOLLOWUP_TRACK_RE = re.compile(r"(借给|转交|放在|拿去|手里|那儿|那里|刚才|它|他|她|那个|这把|这个)")
_USER_PROVIDED_TEXT_RE = re.compile(r"(?:概括|总结|翻译|改写|润色|缩写)(?:下面|以下|这段)")
_QUESTION_OR_CMD_RE = re.compile(
    r"(什么|哪些|哪个|哪种|多少|怎么|如何|为何|为什么|谁|哪里|在哪|是否|能否|可否|吗|呢|"
    r"请问|解释|介绍|对比|比较|列举|列出|给出|说说|讲讲)"
)
_CONTINUATION_TAIL_RE = re.compile(
    r"(?:可以分为|分为|主要包括|包括|是指|是由|被称为|位于|通常用于|随着|道路上|过程中)$"
)
_LLM_DOMAIN_CUE_RE = re.compile(
    r"(大语言模型|大模型|语言模型|LLM|GPT|Transformer|注意力|微调|SFT|DPO|RLHF|PPO|LoRA|"
    r"对齐|RAG|检索增强|思维链|CoT|工具学习|智能体|Agent|多模态|合成数据|综述|论文|文献|"
    r"机器翻译|知识图谱|评估|上下文学习|ICL|幻觉|强化学习|奖励模型|预训练|分词)"
)


def _is_continuation_prefix(text: str) -> bool:
    """Detect incomplete prose prefixes intended for unwrapped continuation rather than RAG/QA."""
    s = text.strip()
    if len(s) < 5 or s in _GREETING_RESETS:
        return False
    if s.endswith(("？", "?", "。", "！", "!", "”", "\"", "'", "》", ")", "）")):
        return False
    if (
        _CATALOG_QUERY_RE.match(s)
        or _OFFLINE_REALTIME_RE.search(s)
        or _DOC_INTENT_RE.search(s)
        or _USER_PROVIDED_TEXT_RE.search(s)
        or _QUESTION_OR_CMD_RE.search(s)
    ):
        return False
    return s.endswith(("，", ",", "、", "：", ":", "——", "……")) or bool(_CONTINUATION_TAIL_RE.search(s))


def generate_continuation(
    model: ModernGPT,
    tok: Any,
    prefix: str,
    *,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.22,
    no_repeat_ngram_size: int = 5,
) -> str:
    """Continue a prose prefix directly using unwrapped sequence generation."""
    bos_id = int(tok.token_to_id(BOS_TOKEN))
    eos_id = int(tok.token_to_id(EOS_TOKEN))
    eot_id = int(tok.token_to_id(EOT_TOKEN))
    raw_ids = tok.encode(prefix).ids
    ids = [bos_id, *raw_ids] if not raw_ids or raw_ids[0] != bos_id else raw_ids
    out_ids = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        stop_ids={eos_id, eot_id},
        device=device,
    )
    cont = tok.decode(out_ids, skip_special_tokens=True).lstrip("\n")
    cont = re.split(r"\n+(?:依据材料|材料：|问题[：:]|答案[：:])", cont, maxsplit=1)[0]
    full = (prefix + cont).strip()
    if len(full) > len(prefix) + 20 and "。" in full:
        q_pos = full.find("？", len(prefix) + 15)
        if q_pos != -1:
            last_period = full.rfind("。", len(prefix), q_pos)
            if last_period > len(prefix) + 12:
                full = full[: last_period + 1]
    if full and not full.endswith(("。", "！", "？", "!", "?")) and len(full) > len(prefix) + 20:
        last_end = max(full.rfind("。"), full.rfind("！"), full.rfind("？"))
        if last_end > len(prefix) + 12:
            full = full[: last_end + 1]
    return full


def _format_catalog_reply(chunks: list[dict[str, Any]]) -> str:
    papers = sorted({str(c.get("paper", "")) for c in chunks if c.get("paper")})
    if not papers:
        return "当前未加载本地文献索引。"
    listed = "；".join(f"《{p[:-4] if p.lower().endswith('.pdf') else p}》" for p in papers)
    return f"本地文献库共收录 {len(papers)} 篇中文大语言模型文献（{len(chunks)} 个检索片段）：{listed}。你可以直接针对其中任意主题提问，我会自动检索原文并回答。"


def _try_auto_rag_prompt(
    clean_q: str,
    chunks: list[dict[str, Any]],
    history: list[tuple[str, str]],
    *,
    retrieval_k: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Automatically retrieve grounded paper context for domain knowledge questions without /rag."""
    if not chunks or len(clean_q) <= 4 or clean_q in _GREETING_RESETS:
        return "", []
    if _is_continuation_prefix(clean_q):
        return "", []
    if _OFFLINE_REALTIME_RE.search(clean_q) or _USER_PROVIDED_TEXT_RE.search(clean_q):
        return "", []
    if history and _FOLLOWUP_TRACK_RE.search(clean_q):
        return "", []
    if len(chunks) >= 50 and not _LLM_DOMAIN_CUE_RE.search(clean_q):
        return "", []
    return build_rag_prompt(
        clean_q,
        chunks,
        top_k=retrieval_k,
        min_score_override=21.5 if len(chunks) >= 50 else None,
    )


def _is_degenerate_reply(reply: str, history: list[tuple[str, str]]) -> bool:
    """Detect rhythmic self-repetition loops or near-duplicate echoes of prior turns."""
    s = reply.strip()
    if not s:
        return True
    zh = [c for c in s if "\u4e00" <= c <= "\u9fff"]
    if len(zh) >= 14:
        ttr = len(set(zh)) / len(zh)
        min_ttr = 0.63 if len(zh) < 60 else (0.48 if len(zh) < 120 else 0.36)
        if ttr < min_ttr:
            return True
    if re.search(r"(.{8,}?)\1{2,}", s):
        return True
    if len(zh) >= 10:
        bigrams = Counter(f"{zh[i]}{zh[i + 1]}" for i in range(len(zh) - 1))
        limit = 3 if len(zh) < 60 else (6 if len(zh) < 120 else 10)
        if bigrams.most_common(1)[0][1] >= limit:
            return True
    if len(s) >= 8:
        cur_grams = {s[i : i + 3] for i in range(len(s) - 2)}
        for _, prev_a in history[-2:]:
            if s == prev_a:
                return True
            if len(prev_a) >= 8 and cur_grams:
                prev_grams = {prev_a[i : i + 3] for i in range(len(prev_a) - 2)}
                if prev_grams and len(cur_grams & prev_grams) / max(1, len(cur_grams | prev_grams)) >= 0.65:
                    return True
    return False


def _answer_once(
    query: str,
    model: ModernGPT,
    tok: Any,
    chunks: list[dict[str, Any]],
    history: list[tuple[str, str]],
    *,
    device: torch.device,
    rag_mode: bool,
    retrieval_k: int,
    max_new_tokens: int,
    temperature: float | None,
    keep_history: bool = True,
    auto_rag: bool = True,
    evidence: EvidenceTurn | None = None,
    course_chunks: list[dict[str, Any]] | None = None,
) -> str:
    if evidence is None or not keep_history:
        evidence = EvidenceTurn()
    query = query.strip().lstrip("\ufeff").strip()
    explicit_raw = query.startswith("/raw ")
    explicit_course = bool(re.match(r"^(?:/course\s+|课件[:：]\s*)", query))
    explicit_rag = rag_mode or explicit_course or query.startswith("/rag ")
    clean_q = re.sub(r"^(?:/(?:rag|course|raw)\s+|课件[:：]\s*)", "", query).strip()
    temp = 0.0 if temperature is None else temperature
    if explicit_raw or (not explicit_rag and _is_continuation_prefix(clean_q)):
        evidence.clear()
        return generate_continuation(
            model,
            tok,
            clean_q,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temp if temp > 0 else 0.55,
        )
    if not explicit_course and _PAGE_QUERY_RE.fullmatch(clean_q):
        return _source_lines(evidence) if evidence.hits else "当前没有可追溯的文献回答。请先用 /rag 或「课件：」提问。"
    if not explicit_rag and chunks and _CATALOG_QUERY_RE.match(clean_q):
        evidence.clear()
        return _format_catalog_reply(chunks)

    explicit_doc_query = bool(auto_rag and _DOC_INTENT_RE.search(clean_q))
    explicit_rag = explicit_rag or explicit_doc_query

    rag_prompt, hits = "", []
    question = clean_q
    if evidence.hits and not explicit_course and not query.startswith("/rag ") and (
        _EVIDENCE_FOLLOWUP_RE.match(clean_q) and not _OFFLINE_REALTIME_RE.search(clean_q)
        and not _USER_PROVIDED_TEXT_RE.search(clean_q)
    ):
        question = evidence.question
        hits = evidence.hits
        rag_prompt = _format_rag_prompt(f"上一问：{question}\n追问：{clean_q}", hits)
    elif explicit_rag:
        search_chunks = course_chunks if explicit_course else chunks
        evidence.clear()
        if not search_chunks:
            return "未加载课件索引，无法进行课件检索。" if explicit_course else "未加载论文检索索引，无法进行文献检索。"
        if not clean_q:
            return "请在命令后输入问题。"
        rag_prompt, hits = build_rag_prompt(clean_q, search_chunks, top_k=retrieval_k)
        if not rag_prompt:
            return NO_EVIDENCE
    elif auto_rag:
        rag_prompt, hits = _try_auto_rag_prompt(clean_q, chunks, history, retrieval_k=retrieval_k)

    used_rag = bool(rag_prompt)
    temp = 0.0 if temperature is None else temperature
    if used_rag:
        evidence.question = question
        evidence.hits = hits
        evidence.cited = ()
        derived = _td_direction(clean_q, question, hits)
        if derived is not None:
            answer, number = derived
            evidence.cited = (number,)
            return "根据课件公式推导\n" + answer + "\n\n" + _source_lines(evidence)
        budget = model.config.context_length - max_new_tokens - len(tok.encode(DEFAULT_SYSTEM_PROMPT.strip()).ids) - 6
        while len(tok.encode(rag_prompt).ids) > budget:
            hits = hits[:-1]
            if not hits:
                return "证据和问题超出了模型上下文，无法给出可核对的回答。"
            followup = f"上一问：{question}\n追问：{clean_q}" if question != clean_q else question
            rag_prompt = _format_rag_prompt(followup, hits)
        evidence.hits = hits
        turns: list[tuple[str, str | None]] = [(rag_prompt, None)]
    else:
        evidence.clear()
        if clean_q in _GREETING_RESETS or _OFFLINE_REALTIME_RE.search(clean_q):
            history.clear()
        ctx_hist = [(u, a) for u, a in history[-2:] if not (u in _GREETING_RESETS and len(a) > 20)]
        turns = ([*ctx_hist, (clean_q, None)] if keep_history else [(clean_q, None)])

    reply = generate_reply(
        model,
        tok,
        turns,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temp,
    )
    if used_rag:
        markers = tuple(dict.fromkeys(int(number) for number in _CITATION_RE.findall(reply)))
        if _ABSTENTION_RE.match(reply):
            return "检索到了候选片段，但模型未能确认有足够依据作答。\n" + _source_lines(evidence)
        if ("\ufffd" in reply or is_corrupted_tounicode(reply) or _is_degenerate_reply(reply, [])
                or not markers or any(not 1 <= n <= len(hits) for n in markers)):
            return "模型未能给出带可核对引用的回答。\n" + _source_lines(evidence)
        evidence.cited = markers
        return reply + "\n\n" + _source_lines(evidence)
    if not used_rag and keep_history and len(turns) > 1 and _is_degenerate_reply(reply, history):
        # Recover cleanly from multi-turn context collapse without poisoning further turns
        history.clear()
        reply = generate_reply(
            model,
            tok,
            [(clean_q, None)],
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temp,
        )
    if not used_rag and keep_history and not _is_degenerate_reply(reply, []):
        if not history or history[-1][1] != reply:
            history.append((clean_q, reply))
    return reply


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ModernGPT interactive chat."""
    parser = argparse.ArgumentParser(description="ModernGPT 210M 交互对话与论文检索命令行入口")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--ckpt", default="sft_llm", help=f"权重名称 {CKPT_PRESETS} 或 .pt 文件路径")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--course-index", type=Path, default=COURSE_INDEX, help="「课件：」和 /course 使用的索引")
    parser.add_argument("--rag", action="store_true", help="强制每条提问都走论文检索问答")
    parser.add_argument("--no-auto-rag", action="store_true", help="关闭自动文献检索，仅在 `/rag` 或 `--rag` 时检索")
    parser.add_argument("--no-history", action="store_true", help="关闭多轮历史拼接，每轮独立回答")
    parser.add_argument("-q", "--query", help="单轮提问后直接退出")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--top-k", type=int, default=2, help="BM25 检索返回片段数量")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run single-shot or interactive REPL chat with ModernGPT."""
    args = build_arg_parser().parse_args(argv)
    if args.top_k <= 0 or args.max_new_tokens <= 0:
        raise SystemExit("--top-k 和 --max-new-tokens 必须为正数")
    ckpt_path, tok_path = resolve_modern_artifacts(args.run_dir, args.ckpt)
    model, tok, dev = load_modern_assistant(ckpt_path, tok_path, device=args.device)
    chunks: list[dict[str, Any]] = []
    if args.index.is_file():
        chunks = json.loads(args.index.read_text(encoding="utf-8")).get("chunks", [])
    course_chunks = (
        json.loads(args.course_index.read_text(encoding="utf-8")).get("chunks", [])
        if args.course_index.is_file() else []
    )

    history: list[tuple[str, str]] = []
    evidence = EvidenceTurn()
    if args.query:
        ans = _answer_once(
            args.query,
            model,
            tok,
            chunks,
            history,
            device=dev,
            rag_mode=args.rag,
            retrieval_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            keep_history=not args.no_history,
            auto_rag=not args.no_auto_rag,
            evidence=evidence,
            course_chunks=course_chunks,
        )
        print(ans)
        return

    mode_label = "强制检索模式" if args.rag else ("纯对话模式" if args.no_auto_rag else "智能对话+自动文献检索模式")
    print(f"已加载 {ckpt_path} ({dev}) | {mode_label} | /raw 续写 | /clear 清空历史 | /exit 退出")
    while True:
        try:
            q = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in {"/exit", "exit", "quit"}:
            break
        if q == "/clear":
            history.clear()
            evidence.clear()
            print("已清空多轮历史。")
            continue
        if q == "/papers":
            print(_format_catalog_reply(chunks))
            continue
        ans = _answer_once(
            q,
            model,
            tok,
            chunks,
            history,
            device=dev,
            rag_mode=args.rag,
            retrieval_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            keep_history=not args.no_history,
            auto_rag=not args.no_auto_rag,
            evidence=evidence,
            course_chunks=course_chunks,
        )
        print(f"模型: {ans}")


if __name__ == "__main__":
    main()
