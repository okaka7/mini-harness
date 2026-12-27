"""全ステップで共有するリクエスト設定。

ハーネスの設定を 1 か所に集めておくと、ステップ 6(評価)で
「設定を 1 つ変えて比べる」がやりやすくなる。
"""

MODEL = "claude-opus-5-6"

# 拒否(stop_reason == "refusal")されたとき、API 側で別モデルに再試行させる設定。
# ベータ機能なので client.beta.messages 経由で呼ぶ。
BETAS = ["server-side-fallback-2026-07-01"]

REQUEST = {
    "model": MODEL,
    # ストリーミングなのでタイムアウトを気にせず大きめに取る。
    "max_tokens": 64000,
    "thinking": {"type": "adaptive"},
    # このモデルの既定値は medium。明示しておくと後で比較しやすい。
    "output_config": {"effort": "medium"},
    "betas": BETAS,
    "fallbacks": "default",
}
