"""mlx-vlm の上流未修正部分を、モデルサーバー起動時にだけ補うシム。

ゲートウェイは mlx-vlm のモデルサーバーを別プロセスで起動する（server.build_command）。
その起動を `python -m mlx_vlm.server` から `python -m local_llm_server._mlx_vlm_shims` へ
差し替え、パッチを当ててから同じ引数で mlx_vlm.server を __main__ として実行する。

site-packages を直接書き換えない理由: 手動更新が `uv sync` を走らせるため、
venv への直接パッチは黙って失われる。ここに置けばソース側と一緒に追従する。

現在のパッチ:

1. APC の 1 トークンあたりバイト数が短いプロンプトで汚染される（mlx-vlm 0.7.1 時点）
   `_observe_cache_size` は下がることのない最大値で覚えるため、65 トークンのような
   短い要求が 1 回来ると実勢の数倍で固定され、そこから計算する予約がメモリ上限を
   超えて以後すべての保存が見送られる。再起動するまで直らない
   （→ `_patch_apc_rate_poisoning`）。

2. APC のディスク置き場が長いモデルパスで別モデルと共有される（mlx-vlm 0.7.9 時点）
   ディレクトリ名を 128 文字で切り捨てるため、モデルを見分ける指紋（名前の末尾）が
   落ち、頭 128 文字が同じ別モデルが同じ置き場を読み書きする
   （→ `_patch_apc_disk_namespace`）。

3. Qwen4-Exp の n-gram 表の外出し(ple_storage)が 4bit 決め打ち（mlx-vlm 0.7.11 時点）
   量子化の対応表が 4bit affine(g32)と nvfp4(g16)だけで、行の幅・復元の bits と group_size も
   4bit 前提。8bit の表(Qwen3.8-Flash-Next の e4o8 など)や、項目ごとの量子化に mode が無い config を
   読めない。量子化を config と safetensors のヘッダから読む版(``_ple_storage``)を、上流の
   ``mlx_vlm.models.qwen4_exp.ple_storage`` の代わりに入れる（→ `_install_ple_storage`）。
   こちらに無い名前(mlx-vlm 0.8.3 で増えた ``offload_ngram_embeddings`` など)は上流のものを足して使う。

4. n-gram 表を持つモデルを HF の名前のまま読むと、表(e4o8 で 54 GiB)まで常駐させる
   上流は表を外に出すのに「見え方」のフォルダ(config に ple_storage を書いたもの)を要る。モデルの置き場を
   決める ``mlx_vlm.utils.get_model_path`` を包み、表を持つモデルなら見え方を自動で作ってそちらを読む
   （→ `_install_external_view`）。受け付けるモデルの名前は HF の名前のまま。

5. Qwen3.5 系の行ごとのプレフィルで、右パディングの情報が消える（mlx-vlm 0.7.10 時点）
   APC のキャッシュが当たる行と当たらない行を同じバッチでプレフィルすると、短い行は右パディングされ、
   バッチのキャッシュに ``prepare()`` でパディングの情報が付く。ところが Qwen3.5 / Qwen4-Exp のモデルは
   左パディングのある行を 1 行ずつ計算して ``merge`` でキャッシュを作り直し、その情報を落とす。
   以後のチャンクで短い行のパディングが本物のトークンとして読まれ、返事が壊れる
   （「1234567891011…」を上限まで出す）（→ `_patch_row_wise_padding`）。
"""

from __future__ import annotations

import hashlib
import os
import runpy
import sys
from contextvars import ContextVar
from typing import Optional

def _patch_apc_extra_hash() -> None:
    """APC の照合キーから inputs_embeds / attention_mask を除外する。

    上流の問題（mlx-vlm 0.6.9 時点）: サーバーの連続バッチング経路は**全リクエスト**で
    get_input_embeddings を呼び、prompt_kwargs に inputs_embeds を積む（BatchGenerator の
    前提。server/generation.py の _gpu_embed）。一方 APC の照合キー semantic_extra_hash は
    media["embeddings"] として inputs_embeds を、media["masks"] として attention_mask を
    **テンソル内容ごと**ハッシュする。テキストの埋め込みはトークン列から決定的に決まる
    ので、これはプロンプト全体を照合キーへ焼き込むのと同じ — 1 トークンでも違えば
    キーが変わり、exact キャッシュの**前方一致が完全一致に退化**する
    （実測: exact_stores だけ増えて exact_hits は 0。同一プロンプトの再送だけ当たる）。

    埋め込みとマスクを除いても照合の安全性は落ちない:
      - exact キャッシュのエントリは**トークン列そのもの**を持ち、照合は
        token_tuple[:n] == entry.token_ids で行われる。テキストの同一性はここで担保される
      - 画像は image_hash（pixel_values の内容ハッシュ）が別枠で残る
      - 音声・動画（input_features / pixel_values_videos）もそのまま残す
    """
    try:
        from mlx_vlm import apc as _apc
    except Exception:
        return
    original = getattr(_apc, "semantic_extra_hash", None)
    if original is None or getattr(original, "_llmserver_patched", False):
        return  # 上流が実装を変えた / 適用済み。触らない

    def semantic_extra_hash(*, media=None, **kwargs):
        if media:
            media = {k: v for k, v in media.items()
                     if k not in ("embeddings", "masks")}
        return original(media=media, **kwargs)

    semantic_extra_hash._llmserver_patched = True  # type: ignore[attr-defined]
    _apc.semantic_extra_hash = semantic_extra_hash
    # ar.py は `from .. import apc as _apc` のモジュール参照経由で呼ぶため、
    # モジュール属性の差し替えだけで全呼び出し箇所に効く


#: この数より短いプロンプトの観測は「1 トークンあたりのバイト数」の見積りに採らない。
#: KV は一定の粒度（数百トークン単位）でまとめて確保されるので、短いプロンプトでは
#: その固定費が少ないトークン数で割られ、実勢より何倍も大きい値になる。1024 なら
#: 確保の粒度が紛れても 2 割強の過大に収まり、実用のプロンプトはまず上回る。
_APC_RATE_MIN_TOKENS = 1024


def _patch_apc_rate_poisoning() -> None:
    """短いプロンプト 1 回で APC が止まるのを防ぐ（mlx-vlm 0.7.1 時点）。

    上流の問題: ``APCManager._observe_cache_size`` は 1 トークンあたりのバイト数を
    ``max(これまでの値, size / token_count)`` で覚える。**下がることのない最大値**なので、
    短いプロンプトが 1 回来ると実勢よりはるかに大きい値で固定される。この値は
    ``prefill_reserve = 2 × トークン数 × 1トークンのバイト数`` に使われ、そこが
    メモリ上限を超えると以後**すべての保存が見送られる**（``memory_skips`` が増え続ける）。
    最大値は下がらないので、モデルサーバーを再起動するまで直らない。

    実測（64 層・4bit の 27B、18k トークンのプロンプト）:

    ========================================  ==========  ==================
    条件                                      見積り      同じプロンプトの再送
    ========================================  ==========  ==================
    起動直後                                  2.7 GB      9.9 秒（前方一致あり）
    間に 65 トークンの要求を 1 回挟む         81.5 GB     162 秒（前方一致なし）
    ========================================  ==========  ==================

    65 トークンの要求は珍しくない（会話の題を付ける・要約するといった短い呼び出し）。
    エージェントは会話の頭でそれを送ることがあり、その 1 回で以降の全手番が
    毎回フルのプリフィルになる。

    直し方: 短いプロンプトの観測では見積りを上げない。``_prefill_reserve_bytes`` は
    上流の式のまま引き直したいので、``size=0`` でもう一度呼ぶ（最大値なので見積りは
    動かず、予約だけが信頼できる値で計算し直される）。
    """
    try:
        from mlx_vlm import apc as _apc
    except Exception:
        return
    manager = getattr(_apc, "APCManager", None)
    original = getattr(manager, "_observe_cache_size", None)
    if (manager is None or original is None
            or getattr(original, "_llmserver_patched", False)):
        return  # 上流が実装を変えた / 適用済み。触らない

    def _observe_cache_size(self, size: int, token_count: int) -> None:
        before = getattr(self, "_bytes_per_token", None)
        original(self, size, token_count)
        if before is None or token_count <= 0 or token_count >= _APC_RATE_MIN_TOKENS:
            return
        if getattr(self, "_bytes_per_token", before) <= before:
            return  # 短くても見積りを上げていないなら触らない
        self._bytes_per_token = before
        original(self, 0, token_count)  # 予約だけを元の見積りで引き直す

    _observe_cache_size._llmserver_patched = True  # type: ignore[attr-defined]
    manager._observe_cache_size = _observe_cache_size


#: 行ごとのプレフィルを持つモデル(モジュール, クラス)。Qwen3.5 系(Ornith も)と Qwen4-Exp(Qwen3.8 Next)。
_ROW_WISE_MODELS = (
    ("mlx_vlm.models.qwen3_5.language", "Qwen3_5Model"),
    ("mlx_vlm.models.qwen4_exp.language", "Qwen4ExpModel"),
)


def _keep_padding_metadata(original):
    """モデルの呼び出しの前後で、作り直されたキャッシュに右パディングの情報を戻す。"""

    def __call__(self, inputs, *args, **kwargs):
        cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
        if not isinstance(cache, list):
            return original(self, inputs, *args, **kwargs)
        before = [(c, getattr(c, "lengths", None), getattr(c, "_right_padding", None),
                   getattr(c, "_lengths", None)) for c in cache]
        out = original(self, inputs, *args, **kwargs)
        embeds = kwargs.get("inputs_embeds", args[0] if args else None)
        steps = (embeds if embeds is not None else inputs).shape[1]
        for i, (old, lengths, right, absolute) in enumerate(before):
            new = cache[i]
            if new is old or new is None:
                continue   # その場で更新された(バッチのまま計算した)キャッシュは上流のまま
            if lengths is not None and getattr(new, "lengths", False) is None:
                new.lengths = lengths - steps          # バッチの道の advance(steps) と同じ
            if right is not None and getattr(new, "_right_padding", False) is None:
                new._right_padding = right             # finalize() でパディングを左へ寄せる
            if absolute is not None and getattr(new, "_lengths", False) is None:
                new._lengths = absolute                # BatchRotatingKVCache(絶対位置なのでそのまま)
        return out

    __call__._llmserver_patched = True  # type: ignore[attr-defined]
    return __call__


def _patch_row_wise_padding() -> list:
    """行ごとのプレフィルのあとも、右パディングの情報を残す（mlx-vlm 0.7.10 時点）。

    上流の問題: APC のキャッシュが当たる行と当たらない行を同じバッチでプレフィルすると、
    ``BatchGenerator._build_mixed_prompt_batch`` は短い行を右パディングし、各キャッシュの
    ``prepare()`` でその情報を付ける(``ArraysCache.lengths``・``BatchKVCache._right_padding``)。
    プレフィルは短い行が読み終わる位置でチャンクを区切り、続くチャンクでは ``lengths`` のマスクで
    短い行の Gated DeltaNet の状態を止め、最後に ``finalize()`` で KV のパディングを左へ寄せる。

    ところが ``Qwen3_5Model.__call__``(``Qwen4ExpModel`` も同じ形)は、KV に左パディングのある行が
    あると 1 行ずつ計算し、行ごとのキャッシュを ``merge`` で作り直す。``merge`` は上の 2 つを引き継がず、
    直後の ``_restore_batch_padding_metadata`` も ``offset``・``left_padding`` しか戻さない。
    APC のキャッシュが当たらない行は当たる行に合わせて左パディングを持つので、必ずこの道を通る。

    実測（2026-11-05、Ornith-1.5-35B-A3B 4bit、短い行 82 トークン・長い行 1024 トークン(残り 2508 は
    キャッシュ)）: 1 つ目のチャンク(82 トークン)のあと ``lengths`` と ``_right_padding`` が None になり、
    2 つ目のチャンク(941 トークン)で短い行にパディングが流れ込んだ(KV の offset が 82 でなく 1023)。
    短い行の返事は「1234567891011…」を上限まで出した(MTP あり 12/12、なし 7/7)。パディングの無い
    混在バッチ(どちらも 82 トークン)は 9/9 正しく、行ごとの位置(RoPE)は原因ではない。

    直し方: モデルの呼び出しを包み、呼ぶ前の情報を覚えておく。作り直されたキャッシュには、
    ``lengths`` を処理した長さだけ減らして(バッチの道の ``advance`` と同じ)、``_right_padding`` は
    そのまま戻す。その場で更新されたキャッシュには触らない。
    """
    import importlib

    patched = []
    for module_name, class_name in _ROW_WISE_MODELS:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        cls = getattr(module, class_name, None)
        original = getattr(cls, "__call__", None)
        if cls is None or original is None:
            continue   # 上流が実装を変えた。触らない
        if not getattr(original, "_llmserver_patched", False):
            cls.__call__ = _keep_padding_metadata(original)
        patched.append(class_name)
    return patched


#: 上流 ``_safe_namespace`` がディレクトリ名を切り捨てる長さ。これより短い名前は切られて
#: いないので、そのまま使う（既存のキャッシュを無効にしない）。
_APC_NAMESPACE_MAX = 128
#: 切り捨てる名前に残す頭の長さ。末尾に "-" と 16 桁の指紋を足して 117 文字に収める。
_APC_NAMESPACE_HEAD = 100


def _patch_apc_disk_namespace() -> None:
    """長いモデルパスの APC ディスク置き場を、別モデルと共有しない名前にする（mlx-vlm 0.7.9 時点）。

    上流の問題: ディスク層の置き場は ``_safe_namespace(apc_disk_namespace(model_path, …))``。
    ``apc_disk_namespace`` は ``"{model_path}#s{版}-{指紋 8 桁}"`` を返すが、
    ``_safe_namespace`` は記号を ``_`` に置き換えたあと **頭 128 文字で切り捨てる**。
    モデルパスが長いと、モデル・アダプタ・KV 量子化を見分ける指紋（末尾）ごと落ちて、
    頭 128 文字が同じ別モデルが同じ置き場を読み書きする。

    実測（2026-10-27）: 同じ親ディレクトリにある Ornith の 122B と 35B が
    ``…_mlx-maker_output_Ornith-`` を共有し、同じシステムプロンプトで前方一致した 122B が
    35B の GatedDeltaNet の畳み込み状態を復元して、長い要求がすべて
    ``[concatenate] … (1,3,8192), (1,1016,12288)`` で落ちた（8192 は 35B、12288 は 122B の次元）。
    短い要求は前方一致しないので通り、共有した頭に当たるまで表に出ない。形が同じモデル
    同士なら落ちずに、互いの KV を黙って読んで誤った出力を返す。

    直し方: 上流の結果が切り捨ての長さに届いたら、頭 100 文字に**切る前の名前全体**の
    SHA-256（16 桁）を足す。指紋は名前全体から取るので、切られた末尾の違いも記号の
    置き換えで潰れた違いも残る。128 文字に届かない名前は上流の結果のまま
    （既存の置き場をそのまま使い続ける）。
    """
    try:
        from mlx_vlm import apc as _apc
    except Exception:
        return
    original = getattr(_apc, "_safe_namespace", None)
    if original is None or getattr(original, "_llmserver_patched", False):
        return  # 上流が実装を変えた / 適用済み。触らない

    def _safe_namespace(name: str) -> str:
        safe = original(name)
        if len(safe) < _APC_NAMESPACE_MAX:
            return safe  # 切り捨てられていない
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
        return f"{safe[:_APC_NAMESPACE_HEAD].rstrip('_')}-{digest}"

    _safe_namespace._llmserver_patched = True  # type: ignore[attr-defined]
    _apc._safe_namespace = _safe_namespace
    # DiskBlockStore.__init__ はモジュールの大域名として呼ぶので、属性の差し替えで効く


STREAM_TOOL_CALLS_ENV = "LOCAL_LLM_STREAM_TOOL_CALLS"
#: リクエストごとの指定（クライアントがこのヘッダーで on/off を選ぶ。ゲートウェイが中継する）。
STREAM_TOOL_CALLS_HEADER = "x-stream-tool-calls"

# いま処理中のリクエストの指定（True / False / None = 指定なし＝モデルの既定）。
_REQUEST_STREAM_TOOL_CALLS: ContextVar[Optional[bool]] = ContextVar(
    "llmserver_stream_tool_calls", default=None)


def _default_stream_tool_calls() -> bool:
    """モデルの既定（gateway.toml の stream_tool_calls → 環境変数 LOCAL_LLM_STREAM_TOOL_CALLS=1）。"""
    return os.environ.get(STREAM_TOOL_CALLS_ENV) == "1"


def _stream_tool_calls_now() -> bool:
    """このリクエストでツール呼び出しの生成中トークンを流すか。指定が無ければモデルの既定。"""
    flag = _REQUEST_STREAM_TOOL_CALLS.get()
    return _default_stream_tool_calls() if flag is None else flag


def _parse_flag(raw: bytes | str | None) -> Optional[bool]:
    if raw is None:
        return None
    v = (raw.decode("latin-1") if isinstance(raw, bytes) else str(raw)).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


class _StreamToolCallsFlag:
    """ASGI ミドルウェア: リクエストの ``X-Stream-Tool-Calls`` を読み、処理中の間だけ文脈に置く。

    ストリーム応答の生成は同じ文脈（から作られたタスク）で走るので、ツール呼び出しの抑止を
    決める箇所（_patch_stream_tool_calls）がリクエストごとの指定を読める。
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw = None
        for k, v in scope.get("headers") or []:
            if k.lower() == STREAM_TOOL_CALLS_HEADER.encode():
                raw = v
                break
        token = _REQUEST_STREAM_TOOL_CALLS.set(_parse_flag(raw))
        try:
            await self.app(scope, receive, send)
        finally:
            _REQUEST_STREAM_TOOL_CALLS.reset(token)


def _install_request_flag() -> str:
    """mlx-vlm の app にリクエストごとの指定を読むミドルウェアを足す（起動前に 1 回）。"""
    try:
        import mlx_vlm.server as _srv
    except Exception as exc:  # noqa: BLE001 - mlx-vlm 無し等。起動は止めない
        return f"per-request not available (mlx_vlm.server unavailable: {exc})"
    app = getattr(_srv, "app", None)
    if app is None or not hasattr(app, "add_middleware"):
        return "per-request not available (no app)"
    if getattr(app, "_llmserver_stream_flag", False):
        return "per-request already installed"
    app.add_middleware(_StreamToolCallsFlag)
    app._llmserver_stream_flag = True
    return "per-request enabled (header X-Stream-Tool-Calls)"


def _patch_stream_tool_calls(log=None) -> str:
    """ツール呼び出しの生成中トークンを、流すと決まったリクエストでは捨てずに流す。

    上流の挙動(mlx-vlm 0.6/0.7): ストリーミング中に生成テキストへ <tool_call> が現れると、
    以後の delta を content から**捨て**、生成終了後に全文を解析した tool_calls を最後の
    1 チャンクにまとめて出す。そのため「ファイル本文を書いている最中の文字」はどのクライアント
    にも届かない(会社リポジトリのエディタのライブ表示が成立しない)。

    このパッチは「捨てる」部分を、流すと決まったリクエストでだけ素通しに変える。流すかどうかは
    リクエストの ``X-Stream-Tool-Calls`` ヘッダー(_install_request_flag)、無ければモデルの既定
    (gateway.toml の stream_tool_calls)。最後の解析済み tool_calls チャンクは full_output(生成全文)
    から作られるので従来どおり出る=ツール呼び出しの正しさは不変。副作用として
    <tool_call>…</tool_call> の生テキストが delta.content に流れるため、受け側
    (local-llm-client 0.8+)が本文から剥がして途中経過として扱う。知らないクライアントには生 JSON が
    本文に見えるので、既定は off で、使うクライアントだけがヘッダーで頼む。

    上流の構造が変わるとパッチが当たらない。その場合は従来の一括挙動に戻るだけで
    壊れはしないが、黙って劣化しないよう結果を文字列で返し、起動ログに出す。
      - mlx-vlm 0.6.x: openai.suppress_tool_call_content(関数)を条件つき素通し版に差し替える
      - mlx-vlm 0.7.x: openai.ToolCallStreamState(クラス)を条件つき素通しの派生に差し替える
    """
    try:
        from mlx_vlm.server import openai as _oa
    except Exception as exc:  # noqa: BLE001 - mlx-vlm 無し等。起動は止めない
        return f"not applied (mlx_vlm.server.openai unavailable: {exc})"

    cls = getattr(_oa, "ToolCallStreamState", None)
    if cls is not None:
        if getattr(cls, "_llmserver_passthrough", False):
            return "already applied (0.7 class)"

        class _PassthroughToolCallStreamState(cls):  # type: ignore[misc,valid-type]
            _llmserver_passthrough = True

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # 流すかどうかは作られた時点(=リクエストの開始)で決める
                self._llmserver_stream = _stream_tool_calls_now()

            def feed(self, text, last: bool = False):
                if not self._llmserver_stream:
                    return super().feed(text, last)
                # 状態(in_tool_call)は追跡しない: 呼び出し側は戻り値の本文しか使わない。
                # None はそのまま(空 delta の抑止は呼び出し側が行う)
                return text

        _oa.ToolCallStreamState = _PassthroughToolCallStreamState
        return "applied (mlx-vlm 0.7: ToolCallStreamState passthrough)"

    fn = getattr(_oa, "suppress_tool_call_content", None)
    if fn is not None:
        if getattr(fn, "_llmserver_passthrough", False):
            return "already applied (0.6 function)"
        orig = fn

        def suppress_tool_call_content(full_output, in_tool_call, tc_start, delta_content):
            if not _stream_tool_calls_now():
                return orig(full_output, in_tool_call, tc_start, delta_content)
            return in_tool_call, delta_content

        suppress_tool_call_content._llmserver_passthrough = True  # type: ignore[attr-defined]
        _oa.suppress_tool_call_content = suppress_tool_call_content
        return "applied (mlx-vlm 0.6: suppress_tool_call_content passthrough)"

    return "not applied (no known suppression hook in mlx_vlm.server.openai)"


_PLE_MODULE = "mlx_vlm.models.qwen4_exp.ple_storage"


def _install_ple_storage() -> str:
    """n-gram 表の置き場を、量子化を決め打ちしない版に差し替える。

    上流の qwen4_exp は表を作るときに ``from .ple_storage import QuantizedMMapNGramEmbedding`` を
    その場で読み込むので、モデルを読む前に sys.modules の項目を差し替えておけば、こちらが使われる。
    """
    try:
        from . import _ple_storage
    except Exception as exc:  # noqa: BLE001 - mlx 無し等。起動は止めない
        return f"not applied ({exc})"
    _borrow_upstream_ple_names(_ple_storage)
    sys.modules[_PLE_MODULE] = _ple_storage
    parent = sys.modules.get(_PLE_MODULE.rsplit(".", 1)[0])
    if parent is not None:
        setattr(parent, "ple_storage", _ple_storage)
    return "applied"


def _borrow_upstream_ple_names(module) -> None:
    """上流の ple_storage にあって、こちらの版に無い名前を足す。

    差し替えはモジュールごとなので、上流が新しく使い始めた名前(0.8.3 の
    ``offload_ngram_embeddings`` / ``OffloadedNGramEmbedding``。浮動小数の表を読み込み時に常駐させない)が
    こちらに無いと、Qwen4-Exp 系のモデルを読む途中で import に失敗する。こちらが受け持つのは
    量子化した表の読み方だけなので、それ以外は上流のものをそのまま使う。
    """
    import importlib

    upstream = sys.modules.get(_PLE_MODULE)
    if upstream is None or upstream is module:
        try:
            upstream = importlib.import_module(_PLE_MODULE)
        except Exception:  # noqa: BLE001 - 上流に無い版なら足すものも無い
            return
    if upstream is module:
        return
    for name, value in vars(upstream).items():
        if not name.startswith("_") and not hasattr(module, name):
            setattr(module, name, value)


def _install_external_view() -> str:
    """n-gram 表を持つモデルは、表を外に出した見え方を読むようにする(HF の名前のまま使える)。

    mlx-vlm はモデルの置き場を必ず ``mlx_vlm.utils.get_model_path`` で決める(サーバーの各所は関数の中で
    読み込む)ので、ここを包めば、受け付けるモデルの名前は変えずに中身だけ見え方に替わる。
    ほかのパッチがサーバーの部品を読み込む前に当てる。
    """
    try:
        import mlx_vlm.utils as utils
        from . import _ple_storage
    except Exception as exc:  # noqa: BLE001 - mlx 無し等。起動は止めない
        return f"not applied ({exc})"
    original = utils.get_model_path
    if getattr(original, "_llmserver_external_view", False):
        return "applied"

    def get_model_path(path_or_hf_repo, *args, **kwargs):
        path = original(path_or_hf_repo, *args, **kwargs)
        try:
            view = _ple_storage.external_view(path)
        except Exception as exc:  # noqa: BLE001 - 見え方を作れなければ元のまま読む
            print(f"[local-llm-server shim] external n-gram view: not used ({exc})", file=sys.stderr, flush=True)
            return path
        if view is None:
            return path
        print(f"[local-llm-server shim] external n-gram view: {view}", file=sys.stderr, flush=True)
        return view

    get_model_path._llmserver_external_view = True  # type: ignore[attr-defined]
    utils.get_model_path = get_model_path
    return "applied"


def _patch_d1_decisions() -> str:
    """Bridge LFM3 d1's native System One API to mlx-vlm 0.7.11 HTTP decisions.

    The HTTP loader checks decision_types/predict, whereas the new d1 class
    exposes system_one. Only that class is adapted; native scoring, calibration,
    media preprocessing and answer fields are returned without alteration.
    """
    try:
        from mlx_vlm.models.d1_lfm3_vl import Model
    except ImportError:
        return "not needed (LFM3 d1 unavailable)"
    if getattr(Model, "decision_types", ()):
        return "not needed (native HTTP decision support present)"
    if not callable(getattr(Model, "system_one", None)):
        return "not applied (no native System One API)"

    def predict(self, processor, state, questions, images=None, **kwargs):
        if kwargs:
            raise ValueError("LFM3 d1 HTTP bridge supports image inputs only")
        engine = getattr(self, "_engine", None)
        if engine is None or engine.processor is not processor:
            self.attach_processor(processor)
        from mlx_vlm.utils import load_image

        media = [load_image(image) for image in images or ()]
        return self.system_one(state, questions, media=media or None)

    Model.decision_types = ("choice", "score", "noul", "number", "text", "date", "box", "boxes")
    Model.decision_media = ("images",)
    Model.predict = predict
    return "applied (native System One to HTTP decisions)"


def _install_inkling2_fast() -> Optional[str]:
    """Inkling 2 Mini の生成を速くする差し替え（→ _inkling2_fast）を、頼まれたときだけ当てる。

    ゲートウェイは Inkling 2 系のモデルサーバーにだけ LOCAL_LLM_INKLING2_FAST を渡す（→ server.py）。
    頼まれていなければ None。失敗しても速くならないだけなので、起動は止めない。
    """
    names = os.environ.get("LOCAL_LLM_INKLING2_FAST", "")
    if not names or names.strip().lower() in ("off", "0", "none"):
        return None
    try:
        from local_llm_server import _inkling2_fast

        applied = _inkling2_fast.install(names.split(","))
    except Exception as exc:
        return f"failed: {exc!r}"
    return ", ".join(applied) or "not found"


def apply() -> None:
    """既知のパッチを全て適用する。失敗しても起動は止めない。"""
    decision = _patch_d1_decisions()
    print(f"[local-llm-server shim] d1: {decision}", file=sys.stderr, flush=True)
    ple = _install_ple_storage()
    view = _install_external_view()
    print(f"[local-llm-server shim] ple_storage: {ple}; external view: {view}", file=sys.stderr, flush=True)
    _patch_apc_extra_hash()
    _patch_apc_rate_poisoning()
    _patch_apc_disk_namespace()
    rows = _patch_row_wise_padding()
    print(f"[local-llm-server shim] row-wise padding: {', '.join(rows) or 'not found'}", file=sys.stderr, flush=True)
    # ツール呼び出しの生成中トークン: パッチは常に当て、流すかはリクエストごとに決める
    # (ヘッダー X-Stream-Tool-Calls。無ければモデルの既定 = gateway.toml の stream_tool_calls)
    result = _patch_stream_tool_calls()
    flag = _install_request_flag()
    default = "on" if _default_stream_tool_calls() else "off"
    print(f"[local-llm-server shim] stream_tool_calls: {result}; default {default}; {flag}",
          file=sys.stderr, flush=True)
    inkling2 = _install_inkling2_fast()
    if inkling2 is not None:
        print(f"[local-llm-server shim] inkling2 fast paths: {inkling2}", file=sys.stderr, flush=True)


def main() -> None:
    apply()
    # sys.argv はそのまま（argv[0] は argparse が見ない）。mlx_vlm.server を __main__ として実行。
    sys.argv[0] = "mlx_vlm.server"
    runpy.run_module("mlx_vlm.server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
