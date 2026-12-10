"""NDC → RxNorm 成分的映射（设计文档 §8.4）。

**为什么需要这一层**：§8.4 规定用药清单"按 RxNorm ingredient 匹配"，而 MIMIC 不带 RxNorm
——`prescriptions` 只有自由文本 `drug` 加 NDC/GSN。智能体输出的是 `rxcui`，真值也必须是
`rxcui`，中间这一步要自己补。

**映射结果是语料的一部分，不是临时缓存。** RxNav 的内容会随时间变，今天解析出的成分
和三年后不一定一样。基准的承诺是"别人几年后还能跑出同样的数字"，所以映射要**落盘成
产物、随数据集一起发布**，而不是每次现查。查一次、存下来、之后只读。

网络请求通过注入的 `fetch` 进来，测试里换成假的——`make gates` 零网络。
"""

from __future__ import annotations

import gzip
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RXNAV = "https://rxnav.nlm.nih.gov/REST"

#: RxNav 服务条款限每个 IP 20 次/秒，超了会被封 IP。按一半跑：同一出口 IP 上可能还有别的任务，
#: 且封的是 IP、重试解决不了，不值得贴着上限走。这是所有线程合计的硬闸。
REQUEST_INTERVAL_S = 0.1
#: 数据机器在国内，单次往返约 1 秒，串行只有约 1 次/秒。8 个并发约 8 次/秒，刚好够把上面的
#: 限速用满而不超——再多线程只会在限速上排队。
WORKERS = 8

#: 发出去的是药品编码，不是患者数据——即使换到完整库也不触碰 DUA 对"第三方 API"的限制。
Fetcher = Callable[[str], dict]

#: MIMIC 的 NDC 是 11 位纯数字。只有长这样的才许发往 RxNav：这一列若混进别的东西
#: （自由文本、错列），发出去的就可能是病历内容，而 DUA 只放行公开药品编码。
NDC_PATTERN = re.compile(r"\d{11}")

#: 映射条目里记下成分是从哪个接口来的——`ndcstatus` 回退救回多少，是判断历史码问题
#: 有多大的直接读数，事后无法从成分本身反推。
VIA_RXCUI = "rxcui"
VIA_NDCSTATUS = "ndcstatus"
_ENTRY_KEYS = {"rxcui", "name", "source"}


class RxNormError(RuntimeError):
    """解析失败。查不到与查错了必须分开：前者是正常结果，后者要报出来。"""


class Pacer:
    """所有线程共用的发令器：相邻两次请求的发出时刻至少隔 `interval` 秒。

    在锁里预约时间槽、到锁外去睡——否则一个线程的睡眠会把其他线程的预约也串行化。
    """

    def __init__(
        self,
        interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if interval < 0:
            raise ValueError(f"请求间隔不能为负：{interval}")
        self._interval = interval
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_slot: float | None = None

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            slot = now if self._next_slot is None else max(now, self._next_slot)
            self._next_slot = slot + self._interval
        if slot > now:
            self._sleep(slot - now)

    def paced(self, fetch: Fetcher) -> Fetcher:
        def call(url: str) -> dict:
            self.wait()
            return fetch(url)

        return call


def _require_ndc(ndc: str) -> None:
    if NDC_PATTERN.fullmatch(ndc) is None:
        raise ValueError("不是 11 位数字的 NDC，拒绝发往 RxNav（值不回显：可能是病历内容）")


def http_fetch(url: str) -> dict:
    # 要 gzip：`allstatus`、`allconcepts` 这类全量清单解压后几十 MB，跨洋明文传输实测会被
    # 中途截断；压缩后约小一个数量级
    request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        raise RxNormError(f"HTTP {exc.code}：{url}") from exc
    except (OSError, EOFError, json.JSONDecodeError) as exc:
        raise RxNormError(f"请求失败：{type(exc).__name__}") from exc


def load_ingredient_map(path: Path) -> dict[str, str]:
    """`scripts/build_rxnorm_map.py` 的产物 → NDC 到成分 rxcui。查无结论（null）的不收。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {ndc: entry["rxcui"] for ndc, entry in payload.items() if entry is not None}



@dataclass(frozen=True)
class RxNavVersion:
    """RxNorm 发布版本（如 "05-Oct-2026"）与 RxNav 接口版本。"""

    version: str
    api_version: str


def rxnav_version(fetch: Fetcher = http_fetch) -> RxNavVersion:
    payload = fetch(f"{RXNAV}/version.json")
    return RxNavVersion(version=payload["version"], api_version=payload["apiVersion"])


def provenance_path(artifact: Path) -> Path:
    """产物旁边的出处文件：`rxnorm_map.json` → `rxnorm_map.json.provenance.json`。"""
    return artifact.with_name(artifact.name + ".provenance.json")


def append_provenance(
    artifact: Path,
    before: RxNavVersion,
    after: RxNavVersion,
    started_at: datetime,
    finished_at: datetime,
    *,
    completed: bool,
) -> None:
    """给产物追加一次构建的出处记录。

    **追加而不是覆盖**：两个产物都是带缓存、可断点续跑的，一份文件里的条目可能来自不同日期、
    甚至不同 RxNorm 发布版本的几次运行，只记最后一次等于谎报。构建期间版本变了，前后两个版本
    都记下——不替它挑一个。中途被打断的运行也要记（`completed=False`）：它查到的条目已经
    写进了产物。
    """
    path = provenance_path(artifact)
    runs = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    run: dict[str, str] = {
        "rxnorm_version": before.version,
        "rxnav_api_version": before.api_version,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "completed": completed,
    }
    if after != before:
        run["rxnorm_version_at_finish"] = after.version
        run["rxnav_api_version_at_finish"] = after.api_version
    runs.append(run)
    path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")

@dataclass(frozen=True)
class Ingredient:
    rxcui: str
    name: str


@dataclass
class NdcResolver:
    """带盘缓存的解析器。`None` 表示"查过了，RxNav 没有"——与"还没查过"分开存。

    查到的条目是 `{"rxcui", "name", "source"}`，`source` 为 `VIA_RXCUI` 或 `VIA_NDCSTATUS`。
    """

    path: Path
    fetch: Fetcher = http_fetch
    _map: dict[str, dict | None] | None = None

    def _load(self) -> dict[str, dict | None]:
        if self._map is None:
            if self.path.is_file():
                self._map = json.loads(self.path.read_text(encoding="utf-8"))
            else:
                self._map = {}
        return self._map

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._load(), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def forget_unresolved(self) -> int:
        """丢掉缓存里的查无结论，返回丢掉几条。

        null 是"用当时的方法查过、没有"。解析方法一改，这些结论就过期了，必须能重查——
        否则改进了方法却永远读到旧结论。查到的条目不动。
        """
        cache = self._load()
        stale = [ndc for ndc, entry in cache.items() if entry is None]
        for ndc in stale:
            del cache[ndc]
        return len(stale)

    def resolve(self, ndc: str) -> Ingredient | None:
        """NDC → 成分。查不到返回 None（正常结果），网络/格式出错抛 RxNormError。"""
        _require_ndc(ndc)
        cache = self._load()
        if ndc not in cache:
            cache[ndc] = self._lookup(ndc, self.fetch)
        entry = cache[ndc]
        return Ingredient(rxcui=entry["rxcui"], name=entry["name"]) if entry is not None else None

    def resolve_all(
        self, ndcs: Sequence[str], *, workers: int, pacer: Pacer
    ) -> Iterator[tuple[str, dict | None | RxNormError]]:
        """批量解析，产出 `(ndc, 条目 | None | RxNormError)`。

        缓存里已有的直接给出、一次请求都不发；其余在线程池里查，每次请求都过 `pacer`
        （一个 NDC 要发 2–3 次请求，限速必须按请求而不是按 NDC 算）。请求失败的产出错误
        对象且**不写缓存**，下次重跑会再查。缓存只在调用方线程里写，工作线程只做网络。
        结果按完成先后产出。
        """
        if len(set(ndcs)) != len(ndcs):
            raise ValueError("NDC 列表有重复：同一个码会被查两遍、覆盖率会重复计数")
        cache = self._load()
        todo = []
        for ndc in ndcs:
            _require_ndc(ndc)
            if ndc not in cache:
                todo.append(ndc)
                continue
            entry = cache[ndc]
            if entry is not None and entry.keys() != _ENTRY_KEYS:
                raise ValueError(f"缓存条目字段认不出（{sorted(entry)}）：{ndc}，旧格式请删掉重建")
        for ndc in ndcs:
            if ndc in cache:
                yield ndc, cache[ndc]

        fetch = pacer.paced(self.fetch)
        pool = ThreadPoolExecutor(workers)
        try:
            futures = {pool.submit(self._lookup, ndc, fetch): ndc for ndc in todo}
            for future in as_completed(futures):
                ndc = futures[future]
                try:
                    entry = future.result()
                except RxNormError as exc:
                    yield ndc, exc
                    continue
                cache[ndc] = entry
                yield ndc, entry
        finally:
            # 出了认不出的错（不是 RxNormError）要立刻停，不能等排队的几千个请求发完
            pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _lookup(ndc: str, fetch: Fetcher) -> dict | None:
        source = VIA_RXCUI
        payload = fetch(f"{RXNAV}/rxcui.json?idtype=NDC&id={ndc}")
        ids = payload.get("idGroup", {}).get("rxnormId") or []
        if not ids:
            # `rxcui?idtype=NDC` **只认当前有效的包装码**。MIMIC 覆盖 2008–2022，
            # 大量 NDC 早已退役：实测华法林、呋塞米、对乙酰氨基酚这些最常用的药
            # 在主接口上全是"查无"，而 `ndcstatus` 查出来是 OBSOLETE 且带着有效 rxcui。
            # 不加这一步，用药 F1 会在临床上最要紧的那批药上系统性失明。
            source = VIA_NDCSTATUS
            status = fetch(f"{RXNAV}/ndcstatus.json?ndc={ndc}").get("ndcStatus", {})
            rxcui = status.get("rxcui")
            ids = [rxcui] if rxcui else []
        if not ids:
            return None
        # 取成分（tty=IN）而不是直接用这个 rxcui：rxcui 落在剂型/规格层级上，
        # "二甲双胍 500mg 片"与"二甲双胍 850mg 片"是两个 rxcui 但同一种药。
        # §8.4 要的是成分级匹配，否则换个规格就算成换药。
        related = fetch(f"{RXNAV}/rxcui/{ids[0]}/related.json?tty=IN")
        for group in related.get("relatedGroup", {}).get("conceptGroup", []):
            for concept in group.get("conceptProperties", []):
                return {"rxcui": concept["rxcui"], "name": concept["name"], "source": source}
        return None


@dataclass(frozen=True)
class CoverageReport:
    distinct_ndcs: int
    resolved: int
    unresolved: int
    prescription_rows: int
    rows_resolved: int

    @property
    def ndc_share(self) -> float | None:
        return self.resolved / self.distinct_ndcs if self.distinct_ndcs else None

    @property
    def row_share(self) -> float | None:
        """按处方行加权——常用药解析成功比罕见药重要得多。"""
        return self.rows_resolved / self.prescription_rows if self.prescription_rows else None
