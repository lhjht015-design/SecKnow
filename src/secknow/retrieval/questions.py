"""Extract study concepts from exam stems and verify bounded, explicit calculations."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice
from typing import TYPE_CHECKING

from secknow.domain.ids import normalize_text
from secknow.domain.models import SearchHit
from secknow.stores.metadata import segment_for_fts

if TYPE_CHECKING:
    from secknow.retrieval.service import RetrievalService

# Each group is a separate clue. A single broad word must not force a topic.
_RULES = (
    (
        "处理器高速缓存",
        "高速缓存 缓存行 主存 cache",
        (r"\bcache\b|高速缓存", r"\btag\b|标记位|缓存行", r"主存|main memory|cache block"),
    ),
    (
        "TCP 连接管理",
        "三次握手 TCP连接 TCP 建立连接 handshake",
        (r"\btcp\b", r"握手|handshak|建立连接|connection establishment", r"\bsyn\b|\back\b"),
    ),
    (
        "分页与地址转换",
        "分页 页表 页内偏移 逻辑地址 paging page table",
        (
            r"分页|paging|页表|page table",
            r"页大小|页面大小|页长|page size|每页",
            r"逻辑地址|虚拟地址|virtual address|logical address",
            r"物理地址|physical address|tlb",
        ),
    ),
    (
        "进程死锁",
        "死锁 循环等待 资源分配 deadlock",
        (
            r"互斥|占有|持有|不可剥夺|hold and wait",
            r"循环等待|相互等待|等待对方|circular wait",
            r"进程|线程|资源|processes",
            r"死锁|deadlock",
        ),
    ),
    (
        "进程调度",
        "调度 周转时间 等待时间 scheduling",
        (
            r"到达时间|arrival time",
            r"时间片|服务时间|burst time|运行时间",
            r"周转时间|等待时间|turnaround time",
            r"调度|scheduling",
        ),
    ),
    (
        "跨域与预检",
        "CORS 预检请求 同源策略 OPTIONS",
        (
            r"跨域|不同源|不同端口|cross.origin|cors",
            r"\boptions\b|预检|preflight",
            r"origin|浏览器|浏览网页|fetch\(",
            r"自定义请求头|allow.headers|allow.origin",
        ),
    ),
    (
        "HTTP 缓存验证",
        "HTTP 缓存 ETag 协商缓存 304",
        (r"缓存|cache", r"if-none-match|if-modified-since", r"etag|last-modified", r"304|未修改"),
    ),
    (
        "脏读与级联回滚",
        "脏读 级联回滚 事务隔离 dirty read",
        (r"未提交|尚未提交|uncommitted", r"读取|读到|read", r"回滚|abort|rollback"),
    ),
    (
        "事务隔离",
        "事务隔离 脏读 幻读 不可重复读 transaction isolation",
        (
            r"事务|transaction",
            r"未提交|隔离级别|isolation",
            r"两次读取|重复读|幻读|脏读",
            r"查询结果|并发读|回滚|rollback",
        ),
    ),
    (
        "图遍历与搜索树",
        "图遍历 广度优先 深度优先 BFS DFS 搜索树",
        (
            r"广度优先|breadth.first|\bbfs\b",
            r"深度优先|depth.first|\bdfs\b",
            r"连通分量|connected components|遍历树|traversal tree",
        ),
    ),
    (
        "图的广度优先遍历",
        "广度优先搜索 BFS 最短路径 队列",
        (
            r"无权图|unweighted|等权",
            r"最少边|最短路|shortest path|层次遍历",
            r"广度优先|breadth.first|\bbfs\b",
            r"邻接表|顶点|队列|vertices",
        ),
    ),
    (
        "数据库规范化",
        "函数依赖 候选键 范式 BCNF",
        (
            r"关系模式|relational schema",
            r"函数依赖|functional dependenc",
            r"候选码|候选键|candidate key",
            r"范式|normal form|\bbcnf\b",
        ),
    ),
    (
        "图像存储量",
        "图像 位深 像素 存储容量",
        (r"像素|pixel", r"真彩色|位深|bits? per pixel|位色|位/像素", r"未压缩|不压缩|uncompressed"),
    ),
    (
        "二进制表示",
        "无符号 二进制 位数 unsigned",
        (r"无符号|unsigned", r"二进制|binary", r"最大值|取值范围|最大整数|maximum value"),
    ),
)
# Strong bilingual phrases can stand alone. Do not infer a topic from generic
# words such as "tree", "memory" or "search" in isolation.
_ALIASES = (
    (
        "二叉搜索树 二叉查找树 二叉排序树 二叉树 BST",
        r"\bbinary search trees?\b|\bbst\b|二叉查找树|二叉排序树",
    ),
    ("平衡二叉树 平衡树 AVL", r"\bavl trees?\b|height.balanced (?:binary )?tree"),
    ("二叉树 二叉树遍历 中序遍历 binary tree", r"\bbinary trees?\b"),
    ("哈希表 散列表 哈希冲突", r"\bhash tables?\b|open addressing"),
    ("优先队列 二叉堆 堆排序", r"\bpriority queues?\b|binary heap|heap sort"),
    ("最小生成树 生成树 克鲁斯卡尔", r"\bminimum spanning trees?\b"),
    ("拓扑排序 有向无环图 拓扑序", r"\btopological (?:order|sort)\w*\b"),
    ("动态规划 最优子结构 重叠子问题", r"\bdynamic programming\b"),
    ("直接映射 直接映像 高速缓存", r"\bdirect.mapped cache\b"),
    ("组相联 组关联 高速缓存", r"\bset.associative cache\b"),
    ("页面置换 缺页 缺页中断 page replacement", r"\bpage replacement\b|\bpage faults?\b"),
    ("上下文切换 进程切换 进程调度", r"\bcontext switch\w*\b"),
    ("信号量 进程同步 互斥", r"\bsemaphores?\b"),
    ("临界区 互斥 进程同步", r"\bcritical sections?\b"),
    ("拥塞控制 慢启动 拥塞窗口", r"\bcongestion (?:control|window)\b|\bslow start\b"),
    ("滑动窗口 流量控制 发送窗口", r"\bsliding window\b"),
    ("域名系统 域名解析 DNS", r"\bdomain name (?:system|resolution)\b"),
    ("子网掩码 网络地址 子网划分", r"\bsubnet masks?\b|\bsubnetting\b"),
    ("外键 参照完整性 外码", r"\bforeign keys?\b|referential integrity"),
    ("主键 主码 候选键", r"\bprimary keys?\b"),
)
_STOP = set(
    [
        "下列",
        "哪个",
        "以下",
        "正确",
        "错误",
        "选项",
        "关于",
        "什么",
        "多少",
        "假设",
        "计算",
        "根据",
        "其中",
        "需要",
        "一个",
        "说明",
        "问题",
        "设有",
        "采用",
        "可以",
        "系统",
        "已知",
        "则为",
        "请问",
        "given",
        "the",
        "which",
        "following",
        "what",
        "that",
        "this",
        "number",
        "system",
        "with",
        "from",
        "for",
        "are",
        "and",
        "has",
        "using",
        "bytes",
        "regarding",
        "statement",
        "statements",
        "respect",
        "option",
        "options",
        "correct",
        "incorrect",
        "consider",
        "assuming",
        "true",
        "false",
        "denoted",
        "having",
        "such",
        "used",
        "does",
        "will",
    ]
)


@dataclass(frozen=True)
class Focus:
    stem: str
    topics: tuple[str, ...]
    terms: tuple[str, ...]
    anchors: tuple[str, ...]
    calculation: str


def _calculation(stem: str, topics: tuple[str, ...]) -> str:
    if "分页与地址转换" in topics and not re.search(
        r"多级|二级|按字寻址|word.address|two.level|multi.level|层次|hierarchical|反向页表|inverted",
        stem,
    ):
        sizes = re.findall(
            r"(?:页大小|页面大小|页长|每页|page size)"
            r"\s*(?:为|是|of|is|=|:)?\s*(\d{1,8})\s*(kib|kb|mib|mb|bytes?|b|字节)",
            stem,
        )
        widths = re.findall(
            r"(?:逻辑|虚拟)地址(?:空间|长度|宽度)?\s*(?:为|是|有|=|:)?\s*(\d{1,2})\s*位"
            r"|(?<!\d)(\d{1,2})\s*(?:位|-?bit)\s*"
            r"(?:逻辑地址|虚拟地址|logical address|virtual address)",
            stem,
        )
        if len(sizes) == len(widths) == 1:
            value, unit = sizes[0]
            size = int(value) * {"kb": 1024, "kib": 1024, "mb": 1048576, "mib": 1048576}.get(
                unit, 1
            )
            bits = int("".join(widths[0]))
            offset = size.bit_length() - 1
            if size and size == 1 << offset and offset < bits <= 64:
                prefix = f"按字节寻址，页大小 {size} B = 2^{offset} B，页内偏移占 {offset} 位。"
                if re.search(
                    r"页表项(?:数|个数|最多|有多少)|多少(?:个)?页表项"
                    r"|entries in (?:the )?page table|虚拟页数",
                    stem,
                ):
                    return (
                        prefix + f"页号占 {bits} − {offset} = {bits - offset} 位，"
                        f"单级页表最多有 2^{bits - offset} = {1 << (bits - offset):,} 项。"
                    )
                if re.search(r"偏移.*(?:几位|多少位)|offset.*bits", stem):
                    return prefix
    if "图像存储量" in topics and re.search("未压缩|不压缩|uncompressed", stem):
        dims = re.findall(r"(?<!\d)(\d{1,6})\s*[x×*]\s*(\d{1,6})(?!\d)", stem)
        depth = re.findall(r"(?<!\d)(\d{1,2})\s*(?:位色|位真彩色|bits? per pixel|位/像素)", stem)
        if len(dims) == len(depth) == 1 and not re.search("对齐|调色板|文件头|每行填充|帧率", stem):
            x, y = map(int, dims[0])
            n = x * y * int(depth[0])
            if n and n % 8 == 0:
                return f"只计连续像素数据，{x} × {y} × {depth[0]} ÷ 8 = {n // 8:,} 字节。"
    if (
        "二进制表示" in topics
        and re.search("无符号|unsigned", stem)
        and re.search(r"最大值|取值范围|最大整数|maximum value", stem)
    ):
        widths2 = re.findall(r"(?<!\d)(\d{1,2})\s*(?:位|[- ]?bits?)", stem)
        if len(widths2) == 1 and 1 <= int(widths2[0]) <= 64:
            bits = int(widths2[0])
            return (
                f"无符号整数从 0 开始，{bits} 位有 2^{bits} 个状态，"
                f"取值范围为 0 到 {2**bits - 1:,}。"
            )
    return ""


@lru_cache(maxsize=64)
def focus(query: str) -> Focus | None:
    q = normalize_text(query).casefold()
    if len(q) < 7 or q.startswith("笔记:") or "《" in q:
        return None
    option = r"(?:^|\s+|(?<=[?。]))(?:\([a-d]\)|[a-d][.、)](?=\s|\d|[\u4e00-\u9fff]))"
    stem = re.split(option, q, maxsplit=1)[0].strip() or q
    # A simplifying assumption may refer to a second, explicitly excluded topic.
    subject = re.sub(
        r"(?:\bignor(?:e|ing)\b|\bdisregard\b|忽略|不考虑)[^。,.，?!\n]{1,90}(?=[。,.，?!\n]|$)",
        " ",
        stem,
    ).strip() or stem
    matches = []
    for title, words, patterns in _RULES:
        count = sum(bool(re.search(p, subject)) for p in patterns)
        if title == "脏读与级联回滚" and not re.search("事务|transaction", stem):
            continue
        if count >= 2:
            matches.append((count, title, words))
    phrases = []
    for aliases, pattern in _ALIASES:
        head = aliases.split()[0]
        occurrences = list(re.finditer(f"(?:{pattern})|{re.escape(head)}", subject))
        if occurrences:
            phrases.append((occurrences[0].start(), len(occurrences), head, aliases))
    for _, count, head, aliases in sorted(phrases):
        if not any(head in label for _, label, _ in matches):
            matches.append((min(4, count + 1), head, aliases))
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches and len(stem) < 40 and stem == q:
        return None
    topics = tuple(t for _, t, _ in matches[:2])
    terms = [
        t
        for t in dict.fromkeys(segment_for_fts(subject).split())
        if 2 <= len(t) <= 42 and t not in _STOP and not t.isdecimal()
    ]
    terms.sort(
        key=lambda term: (term.isascii() and len(term) >= 3, min(6, len(term))), reverse=True
    )
    expanded = " ".join(w for _, _, w in matches[:2]).casefold().split()
    keys = tuple(dict.fromkeys(terms[:10] + expanded + terms[10:16]))
    if not keys:
        return None
    anchors = tuple(
        dict.fromkeys(w for _, _, words in matches[:2] for w in words.casefold().split()[:3])
    )
    return Focus(subject, topics, keys, anchors, _calculation(stem, topics))


def library_focus(service: RetrievalService, query: str) -> Focus | None:
    """Recover rare terms from the user's own index, including unfamiliar subjects."""
    plan = focus(query)
    if plan is None or len(plan.stem) < 40:
        return plan
    index = service._load_tfidf()
    if not index:
        return plan
    vocabulary = index.vectorizer.vocabulary_
    idf = index.vectorizer.idf_
    candidates = [
        term
        for term in dict.fromkeys(segment_for_fts(plan.stem).split())
        if 2 <= len(term) <= 42 and term not in _STOP and not term.isdecimal()
        and term in vocabulary
    ]
    candidates.sort(key=lambda word: float(idf[vocabulary[word]]), reverse=True)
    if not candidates:
        return plan
    # Keep both original wording and the rule's cross-language expansions.
    terms = tuple(dict.fromkeys(candidates[:6] + list(plan.terms)))
    return replace(plan, terms=terms)


def concept_matches(
    service: RetrievalService, hits: list[SearchHit], plan: Focus
) -> list[SearchHit]:
    """Search the inferred concepts independently so long option lists cannot hide them."""
    if not plan.anchors:
        return hits
    pool = {h.chunk.chunk_id: h for h in hits}
    lexical = service.store.search_fts(" ".join(plan.anchors), top_k=14)
    ids = [key for key, _ in lexical if key not in pool]
    for key, chunk in service.store.get_chunks(ids).items():
        pool[key] = SearchHit(chunk=chunk, rank=len(pool) + 1, score=0.04)
    for key, hit in list(pool.items()):
        title = " ".join((hit.chunk.citation.title, *hit.chunk.section_path)).casefold()
        text = title + " " + hit.chunk.text.casefold()
        terms = [term for term in plan.anchors if term in text]
        if not terms:
            if key in ids:
                del pool[key]
            continue
        bonus = min(
            0.30,
            0.065 * len(terms)
            + 0.10 * (plan.anchors[0] in terms)
            + 0.06 * any(term in title for term in terms),
        )
        pool[key] = hit.model_copy(
            update={
                "channels": {**hit.channels, "concept": bonus},
                "score": hit.score + bonus,
                "explanation": "命中考点相关词 " + "、".join(terms[:3]),
            }
        )
    return sorted(pool.values(), key=lambda item: item.score, reverse=True)


def graph_support(service: RetrievalService, hits: list[SearchHit], plan: Focus) -> list[SearchHit]:
    """Join strong matches through a query-specific keyword, entity or section."""
    if not hits or service.settings.graph_max_hops < 2:
        return hits
    graph = service._load_graph()
    if not graph:
        return hits
    g = graph.graph
    pool = {hit.chunk.chunk_id: hit for hit in hits}
    bridges: dict[str, tuple[str, str, str]] = {}
    for seed in hits[:6]:
        source = seed.chunk.chunk_id
        if source not in g:
            continue
        for node in islice(g.neighbors(source), 80):
            attrs = g.nodes[node]
            label = str(attrs.get("name", "")).casefold()
            if attrs.get("kind") not in {"keyword", "entity", "section"} or len(label) < 2:
                continue
            if not any(term in label for term in plan.terms) or g.out_degree(node) > 32:
                continue
            for target in g.neighbors(node):
                if target != source and g.nodes[target].get("kind") == "chunk":
                    bridges.setdefault(target, (source, node, label))
    ids = [key for key in bridges if key not in pool][:32]
    for key, chunk in service.store.get_chunks(ids).items():
        seed_id, _, _ = bridges[key]
        pool[key] = SearchHit(chunk=chunk, score=pool[seed_id].score * 0.45, rank=len(pool) + 1)
    for key, hit in list(pool.items()):
        if key not in bridges:
            continue
        source, node, label = bridges[key]
        text = (hit.chunk.text + " " + " ".join(hit.chunk.section_path)).casefold()
        extra = [t for t in plan.terms if t in text and t not in label]
        if not extra:
            if key in ids:
                del pool[key]
            continue
        bonus = min(0.09, 0.025 * len(extra))
        pool[key] = hit.model_copy(
            update={
                "score": hit.score + bonus,
                "channels": {**hit.channels, "graph_support": bonus},
                "graph_paths": ((source, node, key), *hit.graph_paths[:1]),
                "explanation": f"通过「{label}」关联，另命中「{extra[0]}」",
            }
        )
    return list(pool.values())
