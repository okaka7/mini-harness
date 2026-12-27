"""ステップ 0: ストリーミングで 1 回だけ呼ぶ。

使い方:
    uv run step0_single_call.py "ハーネスとは何かを 3 行で"

見るポイント:
    - response.content はブロックの配列(thinking / text など)
    - response.stop_reason が「なぜ止まったか」を教えてくれる
    - response.usage がトークン数(ステップ 4 のキャッシュ確認で使う)
"""

import sys

import anthropic

from config import REQUEST


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or "エージェントハーネスとは何かを 3 行で説明して。"

    # 引数なしのクライアントは、環境変数か ant auth login のサインインを自動で使う。
    client = anthropic.Anthropic()

    with client.beta.messages.stream(
        **REQUEST,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        response = stream.get_final_message()

    print("\n")
    print(f"[stop_reason] {response.stop_reason}")
    print(f"[blocks]      {[block.type for block in response.content]}")
    print(f"[usage]       in={response.usage.input_tokens} out={response.usage.output_tokens}")


if __name__ == "__main__":
    main()
