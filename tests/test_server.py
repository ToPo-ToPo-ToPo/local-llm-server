import json
import os
from types import SimpleNamespace

import pytest

import local_llm_server.server as srv
from local_llm_server import (
    BACKENDS,
    MTP_DRAFTERS,
    ServerConfig,
    build_command,
    default_backend,
    parallel_supported,
    parse_host_port,
    resolve_drafter,
)


def test_build_command_mlx(stub_cache):
    cmd = build_command(ServerConfig("mlx", "model", port=8080))
    assert cmd[:3] == [srv.sys.executable, "-m", "mlx_lm.server"]
    assert "--model" in cmd and "8080" in cmd


def _make_hf_cache(tmp_path, repo, files):
    """HF キャッシュ風のレイアウトを作る: models--org--name/snapshots/rev/<files>。"""
    org, name = repo.split("/", 1)
    snap = tmp_path / "hub" / f"models--{org}--{name}" / "snapshots" / "rev1"
    for f in files:
        p = snap / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    return snap


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    """HF_HUB_CACHE を隔離し、`make(repo, files)` で repo を用意できるようにする。"""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return lambda repo, files: _make_hf_cache(tmp_path, repo, files)


@pytest.fixture
def stub_cache(monkeypatch):
    """mlx 系の事前 DL チェック（ensure_cached）を無効化し、コマンド構築だけを検証する。

    ensure_cached 自体の挙動は test_ensure_cached_* で（実物のまま）検証する。
    """
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **_kw: repo)


def test_build_command_llama_parallel_and_thinking(hf_cache):
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    c = ServerConfig("llama-cpp", "org/m-gguf", parallel=4, disable_thinking=True)
    cmd = build_command(c)
    assert cmd[0] == "llama-server"
    assert "--parallel" in cmd and "4" in cmd
    assert "--chat-template-kwargs" in cmd


def test_build_command_uses_provisioned_llama_binary(hf_cache, monkeypatch):
    # プロビジョナが導入した絶対パスが build_command の先頭に入る（未設定なら "llama-server"）。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    c = ServerConfig("llama-cpp", "org/m-gguf")
    assert build_command(c)[0] == "llama-server"          # 既定（未プロビジョン）
    try:
        srv.set_llama_server_binary("/managed/b9946/bin/llama-server")
        assert build_command(c)[0] == "/managed/b9946/bin/llama-server"
    finally:
        srv.set_llama_server_binary(None)                 # 他テストへ影響させない


def test_resolve_gguf_rejects_non_repo_id(hf_cache):
    # model は HF repo-id 専用。実パスや repo-id 形式でないものは弾く
    for bad in ["/abs/model.gguf", "./rel.gguf", "just-a-name", "a/b/c"]:
        with pytest.raises(ValueError):
            srv.resolve_gguf(bad)


def test_resolve_gguf_errors_when_not_cached(hf_cache):
    # repo-id だがキャッシュに無ければエラー
    with pytest.raises(ValueError):
        srv.resolve_gguf("org/not-cached")
    # repo はあるがセレクタに一致する GGUF が無ければエラー
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    with pytest.raises(ValueError):
        srv.resolve_gguf("org/m-gguf:NOPE")


def test_resolve_gguf_repo_id_single_base(hf_cache):
    snap = hf_cache("google/gemma-4-x-gguf", ["gemma-4-x_q4_0.gguf", "gemma-4-x-mmproj.gguf"])
    # mmproj/MTP を除いた本体を選ぶ
    assert srv.resolve_gguf("google/gemma-4-x-gguf") == str(snap / "gemma-4-x_q4_0.gguf")


def test_resolve_gguf_selector_and_ambiguity(hf_cache):
    snap = hf_cache("unsloth/g-gguf", ["base-Q4_K_XL.gguf", "base-Q8_0.gguf", "MTP/g-F16-MTP.gguf"])
    # セレクタでファイルを 1 つに絞れる（MTP ヘッドも選べる）
    assert srv.resolve_gguf("unsloth/g-gguf:F16-MTP") == str(snap / "MTP" / "g-F16-MTP.gguf")
    # セレクタ無しで本体が複数あると曖昧エラー
    with pytest.raises(ValueError):
        srv.resolve_gguf("unsloth/g-gguf")


def test_resolve_gguf_skips_dflash_draft(hf_cache):
    # Muse Glimmer 1.5 の公式 GGUF は DFlash のドラフト（dflash-<本体の名前>.gguf）を同梱する。
    snap = hf_cache("meta-models/Muse-Glimmer-1.5-30B-GGUF", [
        "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    ])
    body = str(snap / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    assert srv.resolve_gguf("meta-models/Muse-Glimmer-1.5-30B-GGUF") == body
    # 量子化名はドラフトにも当たるが、本体を選ぶ
    assert srv.resolve_gguf("meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K") == body
    # ドラフトだけに当たるセレクタなら、ドラフトを選べる
    assert srv.resolve_gguf("meta-models/Muse-Glimmer-1.5-30B-GGUF:dflash") == str(
        snap / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    )
    # 起動コマンドは本体と画像入力用の mmproj を渡し、ドラフトは渡さない
    cmd = build_command(ServerConfig("llama-cpp", "meta-models/Muse-Glimmer-1.5-30B-GGUF"))
    assert cmd[cmd.index("-m") + 1] == body
    assert cmd[cmd.index("--mmproj") + 1] == str(snap / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
    assert not any(os.path.basename(a).startswith("dflash") for a in cmd)


def test_build_command_llama_resolves_repo_id(hf_cache):
    snap = hf_cache("google/g-gguf", ["g_q4_0.gguf", "g-mmproj.gguf"])
    cmd = build_command(ServerConfig("llama-cpp", "google/g-gguf"))
    assert "-m" in cmd and str(snap / "g_q4_0.gguf") in cmd
    # 同スナップショットの mmproj も自動検出される
    assert "--mmproj" in cmd and str(snap / "g-mmproj.gguf") in cmd


def test_build_command_llama_mtp_draft(hf_cache):
    # MTP ヘッド repo-id を draft に指定 → -md ＋ --spec-type draft-mtp
    hf_cache("org/m-gguf", ["m.gguf"])
    hf_cache("org/d-gguf", ["d-F16-MTP.gguf"])
    c = ServerConfig("llama-cpp", "org/m-gguf", draft_model="org/d-gguf:F16-MTP")
    cmd = build_command(c)
    assert "-md" in cmd
    assert "--spec-type" in cmd and "draft-mtp" in cmd


def test_build_command_llama_embedded_mtp(hf_cache):
    # draft_model="self"/"mtp" は埋め込み MTP。-md 無しで --spec-type draft-mtp のみ。
    # vision(--mmproj) と parallel>1 は llama.cpp 側未対応なので付けない。
    hf_cache("org/m-gguf", ["m.gguf"])
    c = ServerConfig("llama-cpp", "org/m-gguf", parallel=4, draft_model="self")
    cmd = build_command(c)
    assert "--spec-type" in cmd and "draft-mtp" in cmd
    assert "-md" not in cmd
    assert "--parallel" not in cmd
    assert build_command(ServerConfig("llama-cpp", "org/m-gguf", draft_model="mtp")).count("--spec-type") == 1


def test_build_command_llama_plain_draft(hf_cache):
    # mtp を含まないドラフトは -md のみ（spec-type は llama.cpp 既定の draft-simple）
    hf_cache("org/m-gguf", ["m.gguf"])
    hf_cache("org/draft-gguf", ["small-draft.gguf"])
    c = ServerConfig("llama-cpp", "org/m-gguf", draft_model="org/draft-gguf")
    cmd = build_command(c)
    assert "-md" in cmd
    assert "draft-mtp" not in cmd


def test_find_sibling_mmproj(tmp_path):
    model = tmp_path / "Qwen3.6-27B-Q4_K_M.gguf"
    model.write_bytes(b"")
    # 隣に mmproj が無ければ None
    assert srv.find_sibling_mmproj(str(model)) is None
    mm = tmp_path / "mmproj-Qwen3.6-27B-BF16.gguf"
    mm.write_bytes(b"")
    assert srv.find_sibling_mmproj(str(model)) == str(mm)


def test_build_command_llama_auto_mmproj(hf_cache):
    snap = hf_cache("org/m-gguf", ["model.gguf", "mmproj-model.gguf"])
    # 隣の mmproj を自動検出して --mmproj に渡す（手動設定不要）
    cmd = build_command(ServerConfig("llama-cpp", "org/m-gguf"))
    assert "--mmproj" in cmd and str(snap / "mmproj-model.gguf") in cmd


def test_build_command_llama_no_mmproj_optout(hf_cache):
    hf_cache("org/m-gguf", ["model.gguf", "mmproj-model.gguf"])
    # 明示的に --no-mmproj を渡したら自動付与しない
    c = ServerConfig("llama-cpp", "org/m-gguf", extra_args=["--no-mmproj"])
    cmd = build_command(c)
    assert "--mmproj" not in cmd and "--no-mmproj" in cmd


def test_build_command_mlx_disable_thinking(stub_cache):
    cmd = build_command(ServerConfig("mlx", "m", disable_thinking=True))
    assert "--chat-template-args" in cmd


def test_build_command_mlx_vlm(stub_cache):
    cmd = build_command(ServerConfig("mlx-vlm", "vision-model", port=8080))
    # mlx_vlm.server は直接ではなくシム経由で起動する（上流の未修正部分を当ててから
    # 同じ引数で mlx_vlm.server を __main__ 実行する。→ _mlx_vlm_shims）
    assert cmd[1:3] == ["-m", "local_llm_server._mlx_vlm_shims"]
    assert "--model" in cmd and "vision-model" in cmd and "8080" in cmd
    # vision は逐次処理。thinking テンプレート引数は付けない
    assert "--chat-template-args" not in cmd


def test_thinking_markers_default_is_gemma4_style():
    # 未収載のモデルは gemma-4-A4B 系のマーカー（従来の固定値）にフォールバックする
    assert srv.thinking_markers("ToPo-ToPo/gemma-4-31b-it-mlx-4bit") == (
        "<|channel>thought", "<channel|>"
    )
    assert srv.thinking_markers("ToPo-ToPo/Qwen3.6-27B-mlx-4bit") == (
        "<|channel>thought", "<channel|>"
    )


def test_build_command_mlx_vlm_mtp_drafter(stub_cache):
    # Gemma 4 MTP: mlx-vlm に --draft-model を渡し、--draft-kind は mtp 固定。
    c = ServerConfig(
        "mlx-vlm", "mlx-community/gemma-4-E4B-it-qat-4bit",
        draft_model="mlx-community/gemma-4-E4B-it-qat-assistant-bf16",
    )
    cmd = build_command(c)
    assert "--draft-model" in cmd
    assert "mlx-community/gemma-4-E4B-it-qat-assistant-bf16" in cmd
    assert cmd[cmd.index("--draft-kind") + 1] == "mtp"  # 公式対応の Gemma 4 MTP に限定


def test_resolve_drafter_auto_qwen36():
    # 既定モデル Qwen3.6-27B-4bit は auto で MTP ドラフターに解決する（実機検証済み）。
    assert resolve_drafter("mlx-community/Qwen3.6-27B-4bit", "auto") == (
        "mlx-community/Qwen3.6-27B-MTP-4bit"
    )


def test_topo_qwen36_mtp_pair_and_drafter_hidden():
    """ToPo-ToPo の Qwen3.6 MLX 3量子化を自作 bf16 MTPへ登録している。"""
    drafter = "ToPo-ToPo/Qwen3.6-27B-MTP-bf16"
    for bits in ("4bit", "8bit", "bf16"):
        target = f"ToPo-ToPo/Qwen3.6-27B-mlx-{bits}"
        assert MTP_DRAFTERS[target] == drafter
        assert resolve_drafter(target, "auto") == drafter
    assert drafter in srv._DRAFTER_REPOS


def test_build_command_mlx_no_draft_support(stub_cache):
    # テキスト専用 mlx には MTP を渡さない（mlx-vlm のみ対応）。
    cmd = build_command(ServerConfig("mlx", "m", draft_model="d"))
    assert "--draft-model" not in cmd and "--draft-kind" not in cmd


def test_build_command_no_draft_by_default(stub_cache):
    # ドラフター未指定なら draft 系フラグは出ない。
    assert "--draft-model" not in build_command(ServerConfig("mlx-vlm", "m"))


def test_resolve_drafter_passthrough_and_none():
    # 明示指定はそのまま、未指定は None。
    assert resolve_drafter("any/model", "x/drafter") == "x/drafter"
    assert resolve_drafter("any/model", None) is None
    assert resolve_drafter("any/model", "") is None


def test_resolve_drafter_auto_known():
    # "auto" は本体名から対応表で引く。
    target = "mlx-community/gemma-4-E4B-it-qat-4bit"
    assert resolve_drafter(target, "auto") == MTP_DRAFTERS[target]


def test_resolve_drafter_auto_nonqat_8bit():
    # 非QAT 8bit（26B-A4B）も auto で引ける。
    target = "mlx-community/gemma-4-26b-a4b-it-8bit"
    assert resolve_drafter(target, "auto") == \
        "mlx-community/gemma-4-26B-A4B-it-assistant-bf16"


def test_resolve_drafter_auto_unknown_raises():
    # 未収載モデルの "auto" は明示指定を促すエラー。
    import pytest
    with pytest.raises(ValueError):
        resolve_drafter("some/unknown-model", "auto")


def test_backend_specs_cover_all_backends():
    # 登録簿 BACKEND_SPECS は公開値 BACKENDS と 1:1（バックエンド追加時の
    # 「表に足し忘れて unknown backend になる」を防ぐ）。name キーも一致していること。
    from local_llm_server.constants import BACKENDS
    assert set(srv.BACKEND_SPECS) == set(BACKENDS)
    assert all(name == spec.name for name, spec in srv.BACKEND_SPECS.items())


def test_backend_spec_unknown_raises():
    with pytest.raises(ValueError):
        srv.backend_spec("no-such-backend")


def test_build_command_mlx_vlm_draft_auto(stub_cache):
    # build_command でも "auto" が解決され、対応ドラフター＋mtp が付く。
    target = "mlx-community/gemma-4-12B-it-qat-4bit"
    cmd = build_command(ServerConfig("mlx-vlm", target, draft_model="auto"))
    assert cmd[cmd.index("--draft-model") + 1] == MTP_DRAFTERS[target]
    assert cmd[cmd.index("--draft-kind") + 1] == "mtp"


def test_build_command_mtp_falls_back_when_drafter_missing(hf_cache, capsys):
    # ドラフター未取得でも本体の起動は止めない（MTP は高速化でしかない）。警告だけ出して
    # --draft-model を落とす。対応表を更新して配ったとき、まだ取得していない PC が
    # 「モデルごと使えない」状態になるのを防ぐ。
    target = "ToPo-ToPo/Qwen3.6-27B-mlx-4bit"
    drafter = MTP_DRAFTERS[target]
    hf_cache(target, ["config.json", "model.safetensors"])   # 本体だけ在る
    cmd = build_command(ServerConfig("mlx-vlm", target, draft_model="auto"))
    assert "--draft-model" not in cmd and "--draft-kind" not in cmd
    assert cmd[cmd.index("--model") + 1] == target          # 本体は通常どおり起動する
    err = capsys.readouterr().err
    assert "MTP 無効で起動します" in err and drafter in err
    assert f"gw pull {drafter}" in err                      # 有効化の手順を案内する


def test_build_command_mtp_falls_back_for_explicit_drafter(hf_cache, capsys):
    # 明示指定（gateway.toml の draft_model）でも同じ。設定ミスや未取得で本体が
    # 起動不能になるより、警告付きで動くほうが実害が小さい。
    target = "org/target-27b"
    hf_cache(target, ["config.json", "model.safetensors"])
    cmd = build_command(
        ServerConfig("mlx-vlm", target, draft_model="org/missing-MTP-bf16")
    )
    assert "--draft-model" not in cmd
    assert "org/missing-MTP-bf16" in capsys.readouterr().err


def test_build_command_mtp_still_applied_when_drafter_present(hf_cache):
    # 取得済みなら従来どおり MTP が付く（フォールバックは未取得時に限る）。
    target = "ToPo-ToPo/Qwen3.6-27B-mlx-4bit"
    drafter = MTP_DRAFTERS[target]
    hf_cache(target, ["config.json", "model.safetensors"])
    hf_cache(drafter, ["config.json", "model.safetensors"])
    cmd = build_command(ServerConfig("mlx-vlm", target, draft_model="auto"))
    assert cmd[cmd.index("--draft-model") + 1] == drafter
    assert cmd[cmd.index("--draft-kind") + 1] == "mtp"


def test_build_command_llama_draft_falls_back_when_missing(hf_cache, capsys):
    # llama-cpp の別ヘッド方式（-md）も同じ。ドラフト GGUF が未取得でも本体は起動する。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    cmd = build_command(
        ServerConfig("llama-cpp", "org/m-gguf", draft_model="org/drafter-gguf:F16-MTP")
    )
    assert "-md" not in cmd and "--spec-type" not in cmd
    assert cmd[0].endswith("llama-server")
    err = capsys.readouterr().err
    assert "speculative decoding 無効で起動します" in err
    assert "org/drafter-gguf:F16-MTP" in err


def test_build_command_llama_draft_still_applied_when_present(hf_cache):
    # 取得済みなら従来どおり -md と MTP 判定が付く。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    hf_cache("org/drafter-gguf", ["d-F16-MTP.gguf"])
    cmd = build_command(
        ServerConfig("llama-cpp", "org/m-gguf", draft_model="org/drafter-gguf:F16-MTP")
    )
    assert cmd[cmd.index("-md") + 1].endswith("d-F16-MTP.gguf")
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"


def test_mtp_status_table_and_explicit(hf_cache, tmp_path):
    # 対応表からの判定（従来どおり）。
    target = "mlx-community/gemma-4-12B-it-qat-4bit"
    assert srv.mtp_status(target) == "available"        # ドラフター未取得
    hf_cache(MTP_DRAFTERS[target], ["config.json", "model.safetensors"])
    assert srv.mtp_status(target) == "ready"
    # 対応表に無いモデルは MTP なし……
    assert srv.mtp_status("org/unlisted-27b") is None
    # ……が、明示指定（gateway.toml の draft_model）があればそれで判定する。
    assert srv.mtp_status("org/unlisted-27b", "org/unlisted-MTP-bf16") == "available"
    hf_cache("org/unlisted-MTP-bf16", ["config.json", "model.safetensors"])
    assert srv.mtp_status("org/unlisted-27b", "org/unlisted-MTP-bf16") == "ready"


def test_mtp_status_explicit_local_path(tmp_path):
    # ローカルパス指定のドラフターは HF キャッシュではなく実ディレクトリの重みを見る。
    d = tmp_path / "MyDrafter"
    d.mkdir()
    assert srv.mtp_status("org/x", str(d)) == "available"   # 重みがまだ無い
    (d / "model.safetensors").write_bytes(b"0" * 16)
    assert srv.mtp_status("org/x", str(d)) == "ready"


def test_qwen38_mtp_pair_and_drafter_hidden():
    # gateway.toml が明示している Qwen3.8 のペアを対応表でも引けること（"auto" 可・一覧に出る）。
    for bits in ("4bit", "8bit", "bf16"):
        target = f"ToPo-ToPo/Qwen3.8-27B-mlx-{bits}"
        assert MTP_DRAFTERS[target] == "ToPo-ToPo/Qwen3.8-27B-MTP-bf16"
        assert resolve_drafter(target, "auto") == "ToPo-ToPo/Qwen3.8-27B-MTP-bf16"
    # ドラフターそのものは「使えるモデル」の発見一覧に出さない。
    assert "ToPo-ToPo/Qwen3.8-27B-MTP-bf16" in srv._DRAFTER_REPOS
    # 対応表に載せない（＝auto で引かせない）ドラフターも一覧からは隠す。
    assert "ToPo-ToPo/DeepSeek-V4-Flash-MTP-bf16" in srv._DRAFTER_REPOS


def test_qwen38_flash_next_mtp_pair():
    # Qwen3.8-Flash-Next（qwen4_exp）も量子化 3 種が同一ドラフターへ解決し、一覧からは隠れる。
    for bits in ("4bit", "8bit", "bf16"):
        target = f"ToPo-ToPo/Qwen3.8-Flash-Next-mlx-{bits}"
        assert MTP_DRAFTERS[target] == "ToPo-ToPo/Qwen3.8-Flash-Next-MTP-bf16"
        assert resolve_drafter(target, "auto") == "ToPo-ToPo/Qwen3.8-Flash-Next-MTP-bf16"
    assert "ToPo-ToPo/Qwen3.8-Flash-Next-MTP-bf16" in srv._DRAFTER_REPOS


# --- 事前 DL 必須（自動ダウンロード無効）の検証 ----------------------------

def test_ensure_cached_ok_when_present(hf_cache):
    # 重み（safetensors）が揃っていれば OK（スナップショットを返す）。
    snap = hf_cache("org/mlx-model", ["config.json", "model.safetensors"])
    assert srv.ensure_cached("org/mlx-model") == str(snap)


def test_ensure_cached_errors_when_not_cached(hf_cache):
    # キャッシュに無ければ案内付きでエラー（自動 DL しない）。
    with pytest.raises(ValueError, match="hf download"):
        srv.ensure_cached("org/not-cached")


def test_ensure_cached_errors_on_incomplete(hf_cache, tmp_path):
    # DL 途中（確定 blob の無い *.incomplete が残存）は「未取得」と同じ扱い。
    hf_cache("org/mlx-model", ["config.json", "model.safetensors"])
    blobs = tmp_path / "hub" / "models--org--mlx-model" / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "abc123.incomplete").write_bytes(b"")
    with pytest.raises(ValueError, match="hf download"):
        srv.ensure_cached("org/mlx-model")


def test_ensure_cached_ignores_incomplete_when_final_blob_exists(hf_cache, tmp_path):
    # 中断→再試行が成功したあとの残骸（確定 blob が既にある .incomplete）は無視する。
    # これを「未取得」と数えると、完全に取得できているモデルが永久に使えなくなる。
    snap = hf_cache("org/mlx-model", ["config.json", "model.safetensors"])
    blobs = tmp_path / "hub" / "models--org--mlx-model" / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "abc123").write_bytes(b"final")                 # 再試行で確定した blob
    (blobs / "abc123.deadbeef.incomplete").write_bytes(b"")  # 前回の残骸
    assert srv.ensure_cached("org/mlx-model") == str(snap)


def _write_index(snap, shards):
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {str(i): s for i, s in enumerate(shards)}}),
        encoding="utf-8",
    )


def test_ensure_cached_errors_on_missing_shard(hf_cache):
    # index が要求するシャードが歯抜けなら未取得。「重みが 1 つはある」で通さない
    # （通すとロードして初めて落ちる）。
    snap = hf_cache("org/sharded", ["config.json", "model-00001-of-00002.safetensors"])
    _write_index(snap, ["model-00001-of-00002.safetensors",
                        "model-00002-of-00002.safetensors"])   # 00002 は未取得
    with pytest.raises(ValueError, match="揃っていません"):
        srv.ensure_cached("org/sharded")


def test_ensure_cached_ok_when_all_shards_present(hf_cache):
    # 全シャードが揃っていれば OK。
    snap = hf_cache("org/sharded-ok", ["model-00001-of-00002.safetensors",
                                       "model-00002-of-00002.safetensors"])
    _write_index(snap, ["model-00001-of-00002.safetensors",
                        "model-00002-of-00002.safetensors"])
    assert srv.ensure_cached("org/sharded-ok") == str(snap)


def test_ensure_cached_rejects_bare_name(hf_cache):
    # repo-id（org/repo）形式でないものは弾く。
    with pytest.raises(ValueError):
        srv.ensure_cached("bare-name")


def test_ensure_cached_accepts_npz_weights(hf_cache):
    # whisper 系の mlx リポジトリは *.npz で重みを持つものがある。
    snap = hf_cache("mlx-community/whisper-tiny", ["config.json", "weights.npz"])
    assert srv.ensure_cached("mlx-community/whisper-tiny") == str(snap)


def test_infer_backend_whisper_before_mlx():
    # whisper 系は id に "mlx" を含むが、STT（whisper）に振り分ける。
    assert srv.infer_backend("mlx-community/whisper-large-v3-mlx") == "whisper"
    assert srv.infer_backend("mlx-community/parakeet-tdt-0.6b") == "whisper"
    # 通常の mlx チャットモデルは従来どおり mlx-vlm。
    assert srv.infer_backend("ToPo-ToPo/Qwen3.6-27B-mlx-4bit") == "mlx-vlm"


def test_build_command_whisper(stub_cache):
    cmd = build_command(ServerConfig("whisper", "mlx-community/whisper-tiny", port=9300))
    assert cmd[1:3] == ["-m", "local_llm_server.stt_server"]
    assert "--model" in cmd and "mlx-community/whisper-tiny" in cmd
    assert "9300" in cmd


def test_infer_backend_tts_before_mlx():
    # TTS の mlx repo は id に "mlx" を含むが、音声合成（mlx-audio）に振り分ける。
    assert srv.infer_backend("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit") == "mlx-audio"
    assert srv.infer_backend("mlx-community/Kokoro-82M-bf16") == "mlx-audio"
    # STT とチャットは従来どおり。
    assert srv.infer_backend("mlx-community/whisper-large-v3-turbo") == "whisper"
    assert srv.infer_backend("ToPo-ToPo/gemma-4-26B-A4B-it-mlx-8bit") == "mlx-vlm"


def test_build_command_mlx_audio_uses_isolated_python(stub_cache, monkeypatch):
    """本体の python では起動しない（依存がぶつかる）。導入済みの隔離 venv の python を使う。"""
    monkeypatch.setattr(srv, "mlx_audio_python", lambda: "/managed/mlx-audio-venv/bin/python")
    cmd = build_command(ServerConfig("mlx-audio", "mlx-community/Kokoro-82M-bf16", port=9310))
    assert cmd[:3] == ["/managed/mlx-audio-venv/bin/python", "-m", "mlx_audio.server"]
    assert cmd[cmd.index("--port") + 1] == "9310"
    # サーバーは起動した場所に logs/ を作るので、ゲートウェイのログ置き場を渡す
    assert cmd[cmd.index("--log-dir") + 1].startswith(srv.log_dir())


def test_build_command_mlx_audio_provisions_on_first_use(stub_cache, monkeypatch):
    """登録が無い（動的ロード）とき、最初の読み上げで隔離 venv を用意し、以後はそれを使う。"""
    from local_llm_server import mlx_audio_provisioner

    state = {"py": None}
    calls = []
    monkeypatch.setattr(srv, "mlx_audio_python", lambda: state["py"])
    monkeypatch.setattr(srv, "set_mlx_audio_python", lambda p: state.__setitem__("py", p))
    monkeypatch.setattr(mlx_audio_provisioner, "ensure_mlx_audio",
                        lambda **k: calls.append(1) or "/managed/mlx-audio-venv/bin/python")
    for _ in range(2):
        cmd = build_command(ServerConfig("mlx-audio", "mlx-community/Kokoro-82M-bf16"))
        assert cmd[0] == "/managed/mlx-audio-venv/bin/python"
    assert calls == [1]


def test_build_command_mlx_requires_predownload(hf_cache):
    # 配線確認: 未取得モデルでは build_command がそのまま起動せずエラーにする。
    with pytest.raises(ValueError, match="hf download"):
        build_command(ServerConfig("mlx-vlm", "org/uncached-model"))


def test_mlx_vlm_in_backends_and_not_parallel():
    assert "mlx-vlm" in BACKENDS
    assert not parallel_supported("mlx-vlm")


def test_default_backend_and_supported():
    assert default_backend() in BACKENDS
    assert parallel_supported("llama-cpp") and not parallel_supported("mlx")


def test_default_backend_is_vision_on_apple_silicon(monkeypatch):
    # Apple Silicon では既定を vision 対応の mlx-vlm にする（既定モデルが多モーダル）。
    monkeypatch.setattr("local_llm_server.server.sys.platform", "darwin")
    monkeypatch.setattr("local_llm_server.server.platform.machine", lambda: "arm64")
    assert default_backend() == "mlx-vlm"
    # それ以外は llama.cpp
    monkeypatch.setattr("local_llm_server.server.sys.platform", "linux")
    assert default_backend() == "llama-cpp"


def test_parse_host_port():
    assert parse_host_port("http://127.0.0.1:8081/v1") == ("127.0.0.1", 8081)


def test_local_server_redirects_output_to_log(monkeypatch, tmp_path):
    # 自動起動サーバーの出力は端末に流さず、ログファイルへ逃がす（対話画面を汚さない）。
    import io
    import contextlib
    from local_llm_server import server as srv_mod
    from local_llm_server import LocalServer, ServerConfig

    monkeypatch.setattr(
        srv_mod, "build_command",
        lambda cfg: ["python", "-c", "import sys; print('NOISE_OUT'); sys.stderr.write('NOISE_ERR\\n')"],
    )
    log = tmp_path / "srv.log"
    server = LocalServer(ServerConfig("mlx", "dummy", "127.0.0.1", 9), log_path=str(log))
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        server.start()
        server.wait()
        server.stop()
    text = log.read_text(encoding="utf-8")
    assert "NOISE_OUT" in text and "NOISE_ERR" in text  # ログへ
    assert "NOISE" not in out.getvalue() and "NOISE" not in err.getvalue()  # 端末へは出さない


def test_local_server_log_directory_failure_leaves_no_partial_state(monkeypatch, tmp_path):
    from local_llm_server import LocalServer, ServerConfig
    from local_llm_server import server as srv_mod

    def fail_makedirs(*_a, **_k):
        raise PermissionError("read-only log directory")

    monkeypatch.setattr(srv_mod.os, "makedirs", fail_makedirs)
    server = LocalServer(
        ServerConfig("mlx", "dummy", "127.0.0.1", 9),
        log_path=str(tmp_path / "logs" / "srv.log"),
    )
    with pytest.raises(PermissionError):
        server.start()
    assert server.pid is None
    assert server._log_file is None


def test_install_shutdown_handlers_converts_sigterm(monkeypatch):
    # SIGTERM を KeyboardInterrupt に変換して、各エントリポイントの finally（stop）を通す。
    import os
    import signal
    from local_llm_server import install_shutdown_handlers

    # Windows も SIGTERM を持つが、os.kill(pid, SIGTERM) は TerminateProcess として即プロセスを
    # 殺す（登録ハンドラは走らない）ため、この変換はそもそも成立せずテストプロセス自体が死ぬ。
    # SIGTERM/SIGHUP 変換は POSIX の運用（kill・端末クローズ）向けなので Windows では skip する。
    if os.name == "nt":
        pytest.skip("SIGTERM conversion is POSIX-only (os.kill terminates on Windows)")
    original = signal.getsignal(signal.SIGTERM)
    try:
        install_shutdown_handlers()
        raised = False
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            # シグナル配送を確実にするため少しだけ待つ（POSIX では即時）
            for _ in range(1000):
                pass
        except KeyboardInterrupt:
            raised = True
        assert raised, "SIGTERM should be re-raised as KeyboardInterrupt"
    finally:
        signal.signal(signal.SIGTERM, original)


def test_stop_kills_process_group(tmp_path):
    # stop() はプロセスグループ全体を止め、バックエンドが起こした孫プロセスも残さない。
    import os
    import time
    from local_llm_server import server as srv_mod
    from local_llm_server import LocalServer, ServerConfig

    if os.name != "posix":
        return
    pidfile = tmp_path / "grandchild.pid"
    # 子(sh)が孫(sleep)を起こし、その PID を書き出す。
    cmd = ["sh", "-c", f"sleep 300 & echo $! > {pidfile}; wait"]
    orig = srv_mod.build_command
    srv_mod.build_command = lambda cfg: cmd
    try:
        server = LocalServer(ServerConfig("mlx", "dummy", "127.0.0.1", 9),
                             log_path=str(tmp_path / "s.log"))
        server.start()
        for _ in range(50):
            if pidfile.exists():
                break
            time.sleep(0.05)
        grand = int(pidfile.read_text().strip())
        server.stop()
        time.sleep(0.3)

        def alive(pid):
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False

        assert not alive(grand), "grandchild process leaked after stop()"
    finally:
        srv_mod.build_command = orig


def test_stop_force_kills_descendant_after_parent_exits(tmp_path, monkeypatch):
    """A TERM-ignoring grandchild must not survive after its direct parent exits."""
    import signal
    import sys
    import time

    from local_llm_server import server as srv_mod

    if os.name != "posix":
        pytest.skip("POSIX process-group semantics")
    pidfile = tmp_path / "stubborn.pid"
    child_code = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(300)"
    )
    parent_code = (
        "import subprocess,sys,time;"
        f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]);"
        f"open({str(pidfile)!r},'w').write(str(p.pid));"
        "time.sleep(300)"
    )
    monkeypatch.setattr(
        srv_mod, "build_command", lambda _cfg: [sys.executable, "-c", parent_code]
    )
    monkeypatch.setattr(srv_mod, "register_worker", lambda *_a: None)
    monkeypatch.setattr(srv_mod, "unregister_worker", lambda *_a: None)
    server = srv_mod.LocalServer(
        srv_mod.ServerConfig("mlx", "dummy"), str(tmp_path / "worker.log")
    )
    server.start()
    try:
        for _ in range(100):
            if pidfile.exists():
                break
            time.sleep(0.02)
        child_pid = int(pidfile.read_text())
        server.stop(grace=0.1)
        assert not srv_mod.pid_is_alive(child_pid)
        assert server._proc is None
    finally:
        if server._proc is not None:
            try:
                os.killpg(os.getpgid(server._proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_stop_keeps_process_and_ledger_when_death_is_unconfirmed(
    tmp_path, monkeypatch
):
    from local_llm_server import server as srv_mod

    class _Proc:
        pid = 5151

        def poll(self):
            return None

    server = srv_mod.LocalServer(
        srv_mod.ServerConfig("mlx", "dummy"), str(tmp_path / "worker.log")
    )
    proc = _Proc()
    server._proc = proc
    server._log_file = open(server.log_path, "a", encoding="utf-8")
    removed = []
    monkeypatch.setattr(srv_mod, "_stop_process_tree", lambda *_a, **_k: False)
    monkeypatch.setattr(srv_mod, "unregister_worker", removed.append)

    server.stop(grace=0.0)

    assert server._proc is proc
    assert server._log_file is None
    assert removed == []


def test_stop_during_start_cancels_and_reaps_spawn(tmp_path, monkeypatch):
    import threading
    import time

    from local_llm_server import server as srv_mod

    building = threading.Event()
    allow_spawn = threading.Event()

    def _build(_config):
        building.set()
        assert allow_spawn.wait(timeout=5)
        return ["fake-backend"]

    class _Proc:
        pid = 5252
        returncode = None

        def poll(self):
            return None

    proc = _Proc()
    monkeypatch.setattr(srv_mod, "build_command", _build)
    monkeypatch.setattr(srv_mod.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(srv_mod, "register_worker", lambda *_a: None)
    removed = []
    monkeypatch.setattr(srv_mod, "unregister_worker", removed.append)
    stopped = []
    monkeypatch.setattr(
        srv_mod,
        "_stop_process_tree",
        lambda p, **_k: stopped.append(p.pid) or True,
    )
    server = srv_mod.LocalServer(
        srv_mod.ServerConfig("mlx", "dummy"), str(tmp_path / "worker.log")
    )
    start_errors = []

    def _start():
        try:
            server.start()
        except Exception as exc:  # noqa: BLE001 - asserted below
            start_errors.append(exc)

    starter = threading.Thread(target=_start)
    stopper = threading.Thread(target=lambda: server.stop(grace=0.0))
    starter.start()
    assert building.wait(timeout=5)
    stopper.start()
    for _ in range(100):
        if server._stop_requested:
            break
        time.sleep(0.01)
    allow_spawn.set()
    starter.join(timeout=5)
    stopper.join(timeout=5)

    assert not starter.is_alive() and not stopper.is_alive()
    assert len(start_errors) == 1
    assert "cancelled" in str(start_errors[0])
    assert server._proc is None
    assert stopped == [5252]
    assert removed == [5252]


def test_find_pids_on_port_filters_to_listener():
    # find_pids_on_port は対象ポートを LISTEN するプロセスだけを返す（全 TCP を拾わない）。
    import os
    import subprocess
    import sys
    import time
    from local_llm_server import find_pids_on_port

    if os.name != "posix":
        return
    code = ('import http.server,socketserver;'
            'socketserver.TCPServer(("127.0.0.1",8097),'
            'http.server.BaseHTTPRequestHandler).serve_forever()')
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        for _ in range(50):
            if find_pids_on_port(8097):
                break
            time.sleep(0.05)
        assert find_pids_on_port(8097) == [proc.pid]
        assert find_pids_on_port(8096) == []  # 別ポートは拾わない
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_models_match():
    from local_llm_server import models_match
    assert models_match("a/Foo", "a/Foo")
    assert models_match("/abs/Qwen3.6-27B-4bit", "mlx-community/Qwen3.6-27B-4bit")  # path vs repo
    assert not models_match("org/gemma-4-31B", "org/Qwen3.6-27B")
    assert models_match(None, "x") and models_match("x", None)  # 不明なら一致扱い（警告しない）


class _Resp:
    """urlopen の戻り値スタブ（/v1/models の JSON を返す context manager）。"""
    def __init__(self, body):
        self._b = body.encode("utf-8")
    def read(self):
        return self._b
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _patch_models(monkeypatch, body):
    import local_llm_server.server as srv
    monkeypatch.setattr(
        srv.urllib.request, "urlopen", lambda url, timeout=5.0: _Resp(body)
    )


def test_running_model_parses_v1_models(monkeypatch):
    import local_llm_server.server as srv

    _patch_models(monkeypatch, '{"data": [{"id": "mlx-community/Qwen3.6-27B-4bit"}]}')
    assert srv.running_model("http://x/v1") == "mlx-community/Qwen3.6-27B-4bit"

    def _boom(url, timeout=5.0):
        raise OSError("down")
    monkeypatch.setattr(srv.urllib.request, "urlopen", _boom)
    assert srv.running_model("http://x/v1") is None  # 取得失敗は None


def test_list_models_returns_all_ids(monkeypatch):
    import local_llm_server.server as srv
    _patch_models(monkeypatch, '{"data": [{"id": "a/Foo"}, {"id": "b/Bar"}, {"id": "c/Baz"}]}')
    assert srv.list_models("http://x/v1") == ["a/Foo", "b/Bar", "c/Baz"]

    def _boom(url, timeout=5.0):
        raise OSError("down")
    monkeypatch.setattr(srv.urllib.request, "urlopen", _boom)
    assert srv.list_models("http://x/v1") == []  # 取得失敗は []


def test_model_available_against_router_catalog(monkeypatch):
    import local_llm_server.server as srv
    # ルーター型サーバー: 先頭は別モデルだが、設定モデルはカタログに含まれる → True（誤警告しない）
    _patch_models(
        monkeypatch,
        '{"data": [{"id": "mlx-community/Qwen3.5-27B-4bit"},'
        ' {"id": "mlx-community/Qwen3.6-27B-4bit"}, {"id": "org/other"}]}',
    )
    assert srv.model_available("http://x/v1", "mlx-community/Qwen3.6-27B-4bit") is True
    # カタログに無いモデル → False
    assert srv.model_available("http://x/v1", "mlx-community/does-not-exist") is False
    # model 未指定は判定不能 → None（警告しない）
    assert srv.model_available("http://x/v1", None) is None

    # 一覧を取得できない場合も None
    def _boom(url, timeout=5.0):
        raise OSError("down")
    monkeypatch.setattr(srv.urllib.request, "urlopen", _boom)
    assert srv.model_available("http://x/v1", "x/y") is None


def test_estimate_model_bytes_llama_cpp(monkeypatch, tmp_path):
    # llama-cpp は本体 GGUF（＋隣の mmproj）のファイルサイズ合計を概算に使う。
    gguf = tmp_path / "model-Q4.gguf"
    gguf.write_bytes(b"x" * 1000)
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"y" * 200)
    monkeypatch.setattr(srv, "resolve_gguf", lambda m: str(gguf))
    cfg = ServerConfig(backend="llama-cpp", model="org/repo:Q4")
    assert srv.estimate_model_bytes(cfg) == 1200  # 本体 1000 ＋ mmproj 200


def test_looks_like_local_path_is_cross_platform():
    """ローカルパス判定は Windows のドライブレター・UNC・逆スラッシュも見る。

    POSIX 限定（"/" "./" "../" "~" だけ）にしていたため、Windows ではローカル変換物の
    登録が repo-id 扱いになり、estimate_model_bytes が None（＝メモリガード無効）に
    落ちていた（CI の windows-latest でのみ失敗して発覚）。
    """
    for spec in ("/abs/model", "./rel", "../up", "~/models/x",
                 r"C:\models\x", "C:/models/x", r"\\server\share\x"):
        assert srv.looks_like_local_path(spec) is True, spec
    for spec in ("org/repo", "ToPo-ToPo/gemma-4-26B-A4B-it-mlx-4bit", "unsloth/x-GGUF:Q4_K_M"):
        assert srv.looks_like_local_path(spec) is False, spec


def test_estimate_model_bytes_mlx_local_dir(tmp_path):
    # ローカル変換物（HF キャッシュではない実ディレクトリ）も見積もれること。
    # repo-id でないためキャッシュ探索には載らず、これが無いとメモリガードが素通しする。
    model = tmp_path / "Some-Model-mlx-4bit"
    model.mkdir()
    assert srv.looks_like_local_path(str(model)), "この OS でローカルパスと判定されない"
    (model / "model-00001-of-00002.safetensors").write_bytes(b"x" * 1000)
    (model / "model-00002-of-00002.safetensors").write_bytes(b"x" * 500)
    (model / "tokenizer.json").write_bytes(b"y" * 999)  # 重み以外は数えない
    cfg = ServerConfig(backend="mlx-vlm", model=str(model))
    assert srv.estimate_model_bytes(cfg) == 1500

    # ドラフター（MTP）も常駐するので合算する。
    draft = tmp_path / "Some-Model-MTP-bf16"
    draft.mkdir()
    (draft / "model.safetensors").write_bytes(b"z" * 300)
    cfg_mtp = ServerConfig(backend="mlx-vlm", model=str(model), draft_model=str(draft))
    assert srv.estimate_model_bytes(cfg_mtp) == 1800

    # 空ディレクトリ（重み未配置）は見積もり不能扱い。
    empty = tmp_path / "Empty-Model"
    empty.mkdir()
    assert srv.estimate_model_bytes(ServerConfig(backend="mlx-vlm", model=str(empty))) is None


def test_estimate_model_bytes_unknown_returns_none(monkeypatch):
    # 解決できない（未キャッシュ）なら None（メモリガードはスキップ）。
    def _boom(m):
        raise ValueError("not cached")
    monkeypatch.setattr(srv, "resolve_gguf", _boom)
    assert srv.estimate_model_bytes(ServerConfig(backend="llama-cpp", model="org/x")) is None
    # mlx で未DL（スナップショット無し）なら None
    assert srv.estimate_model_bytes(
        ServerConfig(backend="mlx-vlm", model="mlx-community/Definitely-Not-Downloaded-xyz")
    ) is None


def _touch(path, data=b"x"):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


def _config(path, model_type, architectures):
    import json
    _touch(path, json.dumps(
        {"model_type": model_type, "architectures": architectures}).encode())


def test_discover_cached_models(monkeypatch, tmp_path):
    # 疑似 HF キャッシュを作り、ダウンロード済みのチャットモデルだけが発見されることを確認する。
    root = tmp_path / "hub"
    # mlx 系（生成アーキ）→ 採用
    _config(str(root / "models--mlx-community--Qwen3.6-27B-4bit/snapshots/a/config.json"),
            "qwen3", ["Qwen3ForCausalLM"])
    _touch(str(root / "models--mlx-community--Qwen3.6-27B-4bit/snapshots/a/model.safetensors"))
    # llama-cpp（本体 1 つ＋ mmproj は除外）
    _touch(str(root / "models--unsloth--Foo-GGUF/snapshots/a/Foo-Q4.gguf"))
    _touch(str(root / "models--unsloth--Foo-GGUF/snapshots/a/mmproj-F16.gguf"))
    # llama-cpp（本体が複数 → 量子化ごとにセレクタ付きで列挙）
    _touch(str(root / "models--multi--Bar-GGUF/snapshots/a/Bar-Q4.gguf"))
    _touch(str(root / "models--multi--Bar-GGUF/snapshots/a/Bar-Q8.gguf"))
    # llama-cpp（本体 1 つ＋ DFlash のドラフトは除外。Muse Glimmer 1.5 の公式 GGUF の形）
    _touch(str(root / "models--meta--Glim-GGUF/snapshots/a/Glim-Q4_K.gguf"))
    _touch(str(root / "models--meta--Glim-GGUF/snapshots/a/dflash-Glim-Q4_K.gguf"))
    # 埋め込みモデル（非チャット）→ 除外
    _config(str(root / "models--intfloat--e5-large/snapshots/a/config.json"),
            "xlm-roberta", ["XLMRobertaModel"])
    _touch(str(root / "models--intfloat--e5-large/snapshots/a/model.safetensors"))
    # 本体の無い repo（mmproj だけ）→ 除外
    _touch(str(root / "models--x--OnlyProj-GGUF/snapshots/a/mmproj.gguf"))
    # モデルでない repo（重みなし）→ 除外
    _touch(str(root / "models--y--JustReadme/snapshots/a/README.md"))
    # Qwen3.6-27B-4bit の MTP ドラフター（揃っている）→ 一覧から除外しつつ本体は mtp="ready"
    _config(str(root / "models--mlx-community--Qwen3.6-27B-MTP-4bit/snapshots/a/config.json"),
            "qwen3", ["Qwen3ForCausalLM"])
    _touch(str(root / "models--mlx-community--Qwen3.6-27B-MTP-4bit/snapshots/a/model.safetensors"))
    # MTP 対応だがドラフター未取得の本体 → mtp="available"
    _config(str(root / "models--mlx-community--gemma-4-E4B-it-qat-4bit/snapshots/a/config.json"),
            "gemma3", ["Gemma3ForCausalLM"])
    _touch(str(root / "models--mlx-community--gemma-4-E4B-it-qat-4bit/snapshots/a/model.safetensors"))

    monkeypatch.setattr(srv, "_hf_hub_cache", lambda: str(root))
    srv._DISCOVER_CACHE["t"] = -1e9  # キャッシュを無効化して再走査させる
    items = srv.discover_cached_models(ttl=0)
    found = {d["id"]: d["backend"] for d in items}
    mtp = {d["id"]: d["mtp"] for d in items}

    assert found["mlx-community/Qwen3.6-27B-4bit"] == "mlx-vlm"
    assert found["unsloth/Foo-GGUF"] == "llama-cpp"
    assert found["multi/Bar-GGUF:Bar-Q4"] == "llama-cpp"
    assert found["multi/Bar-GGUF:Bar-Q8"] == "llama-cpp"
    assert found["meta/Glim-GGUF"] == "llama-cpp"
    assert not any("dflash" in m for m in found)
    assert "intfloat/e5-large" not in found     # 埋め込みは除外
    assert "x/OnlyProj-GGUF" not in found
    assert "y/JustReadme" not in found
    # ドラフターは「使えるモデル」一覧に出さない
    assert "mlx-community/Qwen3.6-27B-MTP-4bit" not in found
    # MTP の利用可否: ドラフターが揃う本体は "ready"、未取得は "available"、非対応は None
    assert mtp["mlx-community/Qwen3.6-27B-4bit"] == "ready"
    assert mtp["mlx-community/gemma-4-E4B-it-qat-4bit"] == "available"
    assert mtp["unsloth/Foo-GGUF"] is None


# --- is_ready: 認証ゲート越しのヘルスチェック --------------------------------

def test_is_ready_treats_auth_gated_as_up():
    """api_key 付きゲートウェイ（/v1/models が 401）も「稼働中」と判定する。

    ここで False になると、TUI の自己ヘルスチェック（起動判定・常駐ポーリング）が
    正常起動したゲートウェイを「応答なし」と誤判定してしまう（回帰防止）。
    """
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _AuthGated(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"error": "missing or invalid API key"}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _AuthGated)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert srv.is_ready(f"http://127.0.0.1:{server.server_address[1]}/v1") is True
    finally:
        server.shutdown()
        server.server_close()


def test_is_ready_false_when_down():
    # 誰も LISTEN していないポートは従来どおり False。
    assert srv.is_ready("http://127.0.0.1:9/v1", timeout=0.3) is False


def test_start_gateway_background_marks_spawn_env(tmp_path, monkeypatch):
    # `gw start` の裏起動（この関数経由）には spawn マークが付く。__main__ はこのマークの
    # 無い直接起動を拒否するので、これが唯一の正規起動経路になる。
    calls = {}
    ready = iter([False, True])  # Popen 前は未起動 → 起動後 ready
    monkeypatch.setattr(srv, "is_ready", lambda url, **k: next(ready))
    monkeypatch.setattr(srv, "find_pids_on_port", lambda port: [])
    monkeypatch.setattr(srv, "gateway_log_path", lambda port: str(tmp_path / "gw.log"))

    class _Proc:
        pid = 4242

        def poll(self):
            return None

    def _fake_popen(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(srv.subprocess, "Popen", _fake_popen)
    pid = srv.start_gateway_background(str(tmp_path), "127.0.0.1", 18799, start_timeout=5)
    assert pid == 4242
    env = calls["kwargs"]["env"]
    assert env["LOCAL_LLM_GW_LAUNCHER"] == "cli"
    assert "PATH" in env  # os.environ を引き継いだ上でマークを足している


def test_background_start_timeout_reaps_only_spawned_process(tmp_path, monkeypatch):
    from local_llm_server import gateway_runtime as runtime

    class _Proc:
        pid = 4243
        returncode = None

        def poll(self):
            return None

    proc = _Proc()
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: proc)
    stopped = []
    clock = iter([0.0, 0.0, 1.0])
    with pytest.raises(TimeoutError, match="4243"):
        runtime.start_gateway_background(
            str(tmp_path),
            port=18800,
            start_timeout=0.5,
            _find_pids=lambda _port: [],
            _admin_status=lambda *_a: None,
            _log_path=lambda _port: str(tmp_path / "gateway.log"),
            _rotate=lambda _path: None,
            _prune=lambda: None,
            _ready=lambda _url: False,
            _stop_spawned=lambda p, **k: stopped.append((p, k)) or True,
            _sleep=lambda _delay: None,
            _monotonic=lambda: next(clock),
        )
    assert stopped == [(proc, {"grace": 0.0, "kill_timeout": 5.0})]


def test_background_start_waits_for_existing_gateway_admin(tmp_path):
    from local_llm_server import gateway_runtime as runtime

    statuses = iter([None, None, {"pid": 91}])
    clock = iter([0.0, 0.0, 0.1])
    pid = runtime.start_gateway_background(
        str(tmp_path),
        port=18801,
        start_timeout=1.0,
        _find_pids=lambda _port: [91],
        _admin_status=lambda *_a: next(statuses),
        _looks_like_gateway=lambda candidate: candidate == 91,
        _pid_alive=lambda _pid: True,
        _log_path=lambda _port: str(tmp_path / "gateway.log"),
        _sleep=lambda _delay: None,
        _monotonic=lambda: next(clock),
    )
    assert pid == 91


def test_background_start_does_not_claim_hung_existing_gateway(tmp_path):
    from local_llm_server import gateway_runtime as runtime

    clock = iter([0.0, 0.0, 1.0])
    with pytest.raises(TimeoutError, match="existing gateway"):
        runtime.start_gateway_background(
            str(tmp_path),
            port=18802,
            start_timeout=0.5,
            _find_pids=lambda _port: [92],
            _admin_status=lambda *_a: None,
            _looks_like_gateway=lambda candidate: candidate == 92,
            _pid_alive=lambda _pid: True,
            _log_path=lambda _port: str(tmp_path / "gateway.log"),
            _sleep=lambda _delay: None,
            _monotonic=lambda: next(clock),
        )


def test_auto_llama_flags_gpu_offloads_all_layers(hf_cache, monkeypatch):
    # GPU（vulkan）で自動導入されていれば -ngl 999 が付く（全層オフロード）。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    monkeypatch.setattr(srv, "llama_provision_info",
                        lambda: {"accel": "vulkan", "build": "b9946"})
    cmd = build_command(ServerConfig("llama-cpp", "org/m-gguf"))
    assert "-ngl" in cmd and "999" in cmd
    assert "--threads" not in cmd  # GPU 時はスレッド指定しない


def test_auto_llama_flags_cpu_sets_threads(hf_cache, monkeypatch):
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    monkeypatch.setattr(srv, "llama_provision_info", lambda: {"accel": "cpu"})
    monkeypatch.setattr(srv, "_physical_cores", lambda: 8)
    cmd = build_command(ServerConfig("llama-cpp", "org/m-gguf"))
    assert cmd[cmd.index("--threads") + 1] == "8"
    assert "-ngl" not in cmd


def test_auto_llama_flags_respects_user_extra_args(hf_cache, monkeypatch):
    # ユーザーが -ngl を明示していれば自動付与しない（尊重する）。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    monkeypatch.setattr(srv, "llama_provision_info", lambda: {"accel": "vulkan"})
    c = ServerConfig("llama-cpp", "org/m-gguf", extra_args=["-ngl", "20"])
    cmd = build_command(c)
    assert cmd.count("-ngl") == 1 and "20" in cmd and "999" not in cmd


def test_auto_llama_flags_noop_when_not_provisioned(hf_cache, monkeypatch):
    # 自動導入していない（system 等）なら何も足さない（既存挙動を壊さない）。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    monkeypatch.setattr(srv, "llama_provision_info", lambda: None)
    cmd = build_command(ServerConfig("llama-cpp", "org/m-gguf"))
    assert "-ngl" not in cmd and "--threads" not in cmd


def test_bench_model_computes_tok_per_s(monkeypatch):
    # bench_model は usage.completion_tokens を実測秒で割って tok/s を出す。
    import json as _json
    import local_llm_server.server as s

    class _Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return _json.dumps({"usage": {"completion_tokens": 100}}).encode()

    times = iter([10.0, 12.0])  # 2 秒経過
    monkeypatch.setattr(s.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(s.urllib.request, "urlopen", lambda req, timeout=0: _Resp())
    r = s.bench_model("org/m", base_url="http://x/v1")
    assert r["tokens"] == 100 and r["seconds"] == 2.0 and r["tok_per_s"] == 50.0


def test_bench_model_raises_on_failure(monkeypatch):
    import local_llm_server.server as s

    def boom(req, timeout=0):
        raise OSError("refused")

    monkeypatch.setattr(s.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError):
        s.bench_model("org/m")


def test_auto_llama_flags_none_accel_is_noop(hf_cache, monkeypatch):
    # provision=system は accel=None で記録される → 素性不明バイナリにフラグを足さない。
    hf_cache("org/m-gguf", ["m-Q4_K_M.gguf"])
    monkeypatch.setattr(srv, "llama_provision_info",
                        lambda: {"accel": None, "provision": "system"})
    cmd = build_command(ServerConfig("llama-cpp", "org/m-gguf"))
    assert "-ngl" not in cmd and "--threads" not in cmd


def test_build_command_vllm(hf_cache, monkeypatch):
    # vllm バックエンドは隔離 venv の python から OpenAI API サーバを起動する。
    hf_cache("org/vllm-model", ["config.json"])
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **k: repo)  # DL チェックは別テスト
    try:
        srv.set_vllm_python("/managed/vllm-venv/bin/python")
        cmd = build_command(ServerConfig("vllm", "org/vllm-model", port=9100))
        assert cmd[0] == "/managed/vllm-venv/bin/python"
        assert cmd[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]
        assert "--model" in cmd and "org/vllm-model" in cmd
        # クライアントに見せる id を repo-id に固定する。
        assert cmd[cmd.index("--served-model-name") + 1] == "org/vllm-model"
        assert "9100" in cmd
    finally:
        srv.set_vllm_python(None)


def test_build_command_vllm_falls_back_to_current_python(hf_cache, monkeypatch):
    hf_cache("org/m", ["config.json"])
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **k: repo)
    srv.set_vllm_python(None)  # 未プロビジョン → 現在の python
    cmd = build_command(ServerConfig("vllm", "org/m"))
    assert cmd[0] == srv.sys.executable


def test_vllm_in_backends():
    assert "vllm" in srv.BACKENDS


def test_build_command_sglang(hf_cache, monkeypatch):
    # sglang バックエンドは隔離 venv の python から launch_server を起動する（--model-path）。
    hf_cache("org/sg-model", ["config.json"])
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **k: repo)
    try:
        srv.set_sglang_python("/managed/sglang-venv/bin/python")
        cmd = build_command(ServerConfig("sglang", "org/sg-model", port=9200))
        assert cmd[0] == "/managed/sglang-venv/bin/python"
        assert cmd[1:3] == ["-m", "sglang.launch_server"]
        # vLLM と違い --model-path を使う。
        assert cmd[cmd.index("--model-path") + 1] == "org/sg-model"
        assert cmd[cmd.index("--served-model-name") + 1] == "org/sg-model"
        assert "9200" in cmd
    finally:
        srv.set_sglang_python(None)


def test_sglang_in_backends():
    assert "sglang" in srv.BACKENDS


def _capture_start_env(monkeypatch, tmp_path, backend, preset_env=None):
    """LocalServer.start() が Popen へ渡す env を捕捉する（実プロセスは起こさない）。"""
    import subprocess
    from local_llm_server import server as srv_mod
    from local_llm_server import LocalServer, ServerConfig

    monkeypatch.setattr(srv_mod, "build_command", lambda cfg: ["true"])
    if preset_env is not None:
        for k, v in preset_env.items():
            monkeypatch.setenv(k, v)

    captured = {}

    class _FakePopen:
        pid = 4242  # start() がワーカー台帳へ記録するのに使う（台帳は conftest で隔離済み）
        def __init__(self, *a, **k):
            captured["env"] = k.get("env")
        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    server = LocalServer(ServerConfig(backend, "dummy", "127.0.0.1", 9),
                         log_path=str(tmp_path / "s.log"))
    server.start()
    return captured["env"]


def test_mlx_vlm_sets_thinking_channel_markers(monkeypatch, tmp_path):
    # mlx-vlm 起動時は gemma-4 系の思考チャネルマーカーを明示設定して漏れを防ぐ。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm")
    assert env["MLX_VLM_THINKING_START_TOKEN"] == "<|channel>thought"
    assert env["MLX_VLM_THINKING_END_TOKEN"] == "<channel|>"


def test_non_mlx_vlm_backend_does_not_set_markers(monkeypatch, tmp_path):
    # 他バックエンド（mlx / llama-cpp）には付けない（無関係なので触らない）。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx")
    assert "MLX_VLM_THINKING_START_TOKEN" not in env


def test_user_override_of_thinking_markers_is_respected(monkeypatch, tmp_path):
    # ユーザーが env で明示していれば上書きしない（setdefault）。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm",
                             preset_env={"MLX_VLM_THINKING_START_TOKEN": "<custom>"})
    assert env["MLX_VLM_THINKING_START_TOKEN"] == "<custom>"


def _inkling_like_snapshot(tmp_path, model_type):
    snap = tmp_path / f"snap-{model_type}"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(snap)


@pytest.mark.parametrize("model_type,expected", [
    ("inkling2_loop", True), ("inkling2", True), ("inkling", False), ("qwen3_5", False),
])
def test_inkling2_server_env_only_for_inkling2(monkeypatch, tmp_path, model_type, expected):
    from local_llm_server import _inkling2_fast

    snap = _inkling_like_snapshot(tmp_path, model_type)
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **_kw: snap)
    env = srv._inkling2_server_env("org/model")
    assert env == (dict(_inkling2_fast.SERVER_ENV) if expected else {})


def test_inkling2_server_env_is_empty_when_not_cached(monkeypatch):
    def missing(repo, **_kw):
        raise ValueError("not cached")

    monkeypatch.setattr(srv, "ensure_cached", missing)
    assert srv._inkling2_server_env("org/model") == {}


def test_mlx_vlm_start_passes_inkling2_env_and_respects_user_values(monkeypatch, tmp_path):
    # Inkling 2 のときだけ、生成の高速化の環境変数を足す。利用者が決めた値は上書きしない。
    snap = _inkling_like_snapshot(tmp_path, "inkling2_loop")
    monkeypatch.setattr(srv, "ensure_cached", lambda repo, **_kw: snap)
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm",
                             preset_env={"MLX_MAX_OPS_PER_BUFFER": "50"})
    assert env["MLX_MAX_OPS_PER_BUFFER"] == "50"
    assert env["MLX_MAX_MB_PER_BUFFER"] == "1000"
    assert env["LOCAL_LLM_INKLING2_FAST"] == (
        "gates,attention,prefill_bound,head,fused_residual,fused_router,fused_gates,step"
    )


def test_mlx_vlm_start_without_inkling2_has_no_inkling2_env(monkeypatch, tmp_path):
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm")
    assert "LOCAL_LLM_INKLING2_FAST" not in env


def test_mlx_vlm_enables_prompt_cache_by_default(monkeypatch, tmp_path):
    # mlx-vlm は APC_ENABLED が無いとプロンプトキャッシュ管理を作らず、毎回フルに
    # プリフィルする（実測: 同一プロンプトの再送で 1623ms → 60ms の差）。既定で有効にする。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm")
    assert env["APC_ENABLED"] == "1"


def test_non_mlx_vlm_backend_does_not_get_apc(monkeypatch, tmp_path):
    # APC は mlx-vlm の機能。他バックエンドには付けない。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx")
    assert "APC_ENABLED" not in env


def test_mlx_vlm_gets_exact_apc_tuning_defaults(monkeypatch, tmp_path):
    # exact モード(gemma4 等のハイブリッド注意機構)向けの既定。上流既定
    # (guard=16 / entries=2)は同一プロンプト再送にしか効かず、エージェント用途の
    # 「共通の前方 + 毎回変わる末尾」では前方一致が一度も当たらない(実測)。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm")
    assert env["APC_EXACT_PREFIX_GUARD_TOKENS"] == "1024"
    assert env["APC_EXACT_CACHE_ENTRIES"] == "8"


def test_prompt_cache_settings_come_from_the_config(monkeypatch, tmp_path):
    # 利用者が触るのは gateway.toml の [prompt_cache]（→ ServerConfig.prompt_cache）。環境変数は
    # モデルサーバーへの受け渡しにだけ使う（人向けの設定口ではない・値をコードに埋めない）。
    import subprocess
    from local_llm_server import server as srv_mod
    from local_llm_server import LocalServer, ServerConfig
    from local_llm_server.backend_core import PromptCacheConfig

    monkeypatch.setattr(srv_mod, "build_command", lambda cfg: ["true"])
    captured = {}

    class _FakePopen:
        pid = 4242
        def __init__(self, *a, **k):
            captured["env"] = k.get("env")
        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    pc = PromptCacheConfig(entries=3, guard_tokens=256, memory_max_gb=12.5, disk=False, disk_max_gb=0)
    LocalServer(ServerConfig("mlx-vlm", "dummy", "127.0.0.1", 9, prompt_cache=pc),
                log_path=str(tmp_path / "s.log")).start()
    env = captured["env"]
    assert env["APC_ENABLED"] == "1" and env["APC_EXACT_CACHE_ENTRIES"] == "3"
    assert env["APC_EXACT_PREFIX_GUARD_TOKENS"] == "256" and env["APC_MEMORY_MAX_GB"] == "12.5"
    assert env["APC_DISK_ENABLED"] == "0" and env["APC_DISK_MAX_GB"] == "0" and "APC_DEBUG" not in env
    # 既定（テーブル無し）: 上限は書かない（mlx-vlm の見積りに任せる）、ディスク層は有効
    env0 = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm")
    assert env0["APC_DISK_ENABLED"] == "1" and "APC_MEMORY_MAX_GB" not in env0


def test_user_can_disable_prompt_cache(monkeypatch, tmp_path):
    # ユーザーが env で明示していれば尊重する（setdefault なので切れる）。
    env = _capture_start_env(monkeypatch, tmp_path, "mlx-vlm",
                             preset_env={"APC_ENABLED": "0"})
    assert env["APC_ENABLED"] == "0"


def test_rotate_log_pushes_generations_and_drops_oldest(tmp_path):
    # 起動のたびに x.log → x-1.log と押し出し、keep 世代を超えた分は捨てる（Ollama 方式）。
    log = tmp_path / "gateway-8799.log"
    for gen in range(1, srv.LOG_ROTATION_COUNT + 1):
        (tmp_path / f"gateway-8799-{gen}.log").write_text(f"gen{gen}")
    log.write_text("current")

    srv.rotate_log(str(log))

    assert not log.exists()                                        # 現行は押し出された
    assert (tmp_path / "gateway-8799-1.log").read_text() == "current"
    assert (tmp_path / "gateway-8799-2.log").read_text() == "gen1"  # 1 つずつ繰り上がる
    # keep 世代で頭打ち。あふれた最古（旧 gen5）は消えている。
    assert (tmp_path / f"gateway-8799-{srv.LOG_ROTATION_COUNT}.log").read_text() == "gen4"
    assert not (tmp_path / f"gateway-8799-{srv.LOG_ROTATION_COUNT + 1}.log").exists()


def test_rotate_log_noop_when_absent(tmp_path):
    # 初回起動（ログがまだ無い）で失敗しない。
    srv.rotate_log(str(tmp_path / "nope.log"))
    assert not (tmp_path / "nope-1.log").exists()


def test_prune_server_logs_keeps_newest(tmp_path):
    # モデルサーバーのログはポート別にファイルが増えるので、新しい順に keep 個だけ残す。
    logs = tmp_path / "logs"
    logs.mkdir()
    for i in range(8):
        p = logs / f"server-{9000 + i}.log"
        p.write_text("x")
        os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))  # 古い→新しい順
    (logs / "gateway-8799.log").write_text("keep me")

    srv.prune_server_logs(directory=str(logs), keep=3)

    remaining = sorted(p.name for p in logs.glob("server-*.log"))
    assert remaining == ["server-9005.log", "server-9006.log", "server-9007.log"]
    assert (logs / "gateway-8799.log").exists()  # ゲートウェイ本体のログは対象外


def test_log_dir_is_cwd_independent(tmp_path, monkeypatch):
    # どこから起動してもログの行き先は同じ固定パス —— 起動したディレクトリに
    # ./.local-llm-server を作らない（旧仕様からの回帰防止）。
    from local_llm_server.constants import log_dir
    monkeypatch.chdir(tmp_path)
    path = log_dir()
    assert not path.startswith(str(tmp_path))
    assert ".local-llm-server" not in path
    assert srv.daemon_log_path(9001).startswith(path)
    assert srv.gateway_log_path(8799).startswith(path)


def test_infer_backend_embed_before_mlx():
    # テキスト埋め込みの repo は id に "mlx" を含むことがあるが、埋め込み（embed）に振り分ける。
    assert srv.infer_backend("google/embeddinggemma-2") == "embed"
    assert srv.infer_backend("mlx-community/embeddinggemma-2-bf16") == "embed"
    assert srv.infer_backend("BAAI/bge-m3") == "embed"
    assert srv.infer_backend("intfloat/multilingual-e5-large") == "embed"
    assert srv.infer_backend("Qwen/Qwen3-Embedding-0.6B") == "embed"
    # STT / TTS / チャットは従来どおり。
    assert srv.infer_backend("mlx-community/whisper-large-v3-turbo") == "whisper"
    assert srv.infer_backend("mlx-community/Kokoro-82M-bf16") == "mlx-audio"
    assert srv.infer_backend("ToPo-ToPo/Qwen3.6-27B-mlx-4bit") == "mlx-vlm"
    assert srv.infer_backend("ToPo-ToPo/gemma-4-26B-A4B-it-mlx-8bit") == "mlx-vlm"


def test_build_command_embed(stub_cache):
    cmd = build_command(ServerConfig("embed", "google/embeddinggemma-2", port=9320))
    assert cmd[1:3] == ["-m", "local_llm_server.embed_server"]
    assert "--model" in cmd and "google/embeddinggemma-2" in cmd
    assert "9320" in cmd


def test_infer_backend_rerank_before_embed():
    # リランカーは id に "bge-" や "mlx" を含むことがあるが、rerank に振り分ける。
    assert srv.infer_backend("Qwen/Qwen3-Reranker-0.6B") == "rerank"
    assert srv.infer_backend("BAAI/bge-reranker-v2-m3") == "rerank"
    assert srv.infer_backend("cl-nagoya/ruri-v3-reranker-310m") == "rerank"
    assert srv.infer_backend("hotchpotch/japanese-reranker-xsmall-v2") == "rerank"
    assert srv.infer_backend("BAAI/bge-m3") == "embed"


def test_build_command_rerank(stub_cache):
    cmd = build_command(ServerConfig("rerank", "cl-nagoya/ruri-v3-reranker-310m", port=9330))
    assert cmd[1:3] == ["-m", "local_llm_server.rerank_server"]
    assert "--model" in cmd and "cl-nagoya/ruri-v3-reranker-310m" in cmd and "9330" in cmd


# --- mlx-vlm 0.8 の起動直後の読み込み（/v1/models は 200 でも推論は 503） ---


def _preloading_upstream(states):
    """/v1/models は常に 200、/health は states を順に返す（尽きたら最後の値）。"""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = {"data": [{"id": "a/b"}]}
            elif self.path == "/health":
                state = states.pop(0) if len(states) > 1 else states[0]
                if state is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = {"status": "healthy", "preload_in_progress": state}
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    return up


def test_preload_in_progress_reads_health():
    from local_llm_server import server_health

    for states, expected in (([True], True), ([False], False), ([None], False)):
        up = _preloading_upstream(list(states))
        try:
            base = f"http://127.0.0.1:{up.server_address[1]}/v1"
            assert server_health.preload_in_progress(base) is expected
        finally:
            up.shutdown()
    assert server_health.preload_in_progress("http://127.0.0.1:9/v1") is False


def test_wait_until_ready_waits_for_mlx_vlm_preload():
    states = [True, True, True, False]
    up = _preloading_upstream(states)
    try:
        cfg = ServerConfig(backend="mlx-vlm", model="a/b", port=up.server_address[1])
        server = srv.LocalServer(cfg, os.devnull)
        server.wait_until_ready(timeout=10, interval=0.01)
        assert states == [False]  # 読み込み中の 3 回は待った
    finally:
        up.shutdown()
